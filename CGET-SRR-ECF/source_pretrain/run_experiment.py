"""Shared source-training helpers for the ECF ablation runner."""
import collections, hashlib, json, os, random, re
from pathlib import Path
import numpy as np
import torch
import yaml
from src.metrics import Evaluator, flatten

ROOT = Path(__file__).resolve().parent
MODS = ('text','text_audio','text_video','all')
class Cfg(dict):
    __getattr__=dict.__getitem__
    __setattr__=dict.__setitem__

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,x):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(tmp,p)

def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
    # Matches the preceding corrected HiLo reproduction training protocol.
    torch.backends.cudnn.enabled=False;torch.backends.cudnn.benchmark=False
    if hasattr(torch.backends.cuda.matmul,'allow_tf32'):torch.backends.cuda.matmul.allow_tf32=False
    if hasattr(torch.backends.cudnn,'allow_tf32'):torch.backends.cudnn.allow_tf32=False

def root(name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',name):raise ValueError('Invalid run name')
    return ROOT/'runs'/name

def source_path(p, name):
    if name not in p['new_sources'] or p.get('imported_sources'):
        raise ValueError('Only newly trained source arms are supported')
    return Path(p['ablation_run_dir']) / 'pretrain' / name

def source_receipt(p, name):
    d = source_path(p, name)
    r = read(d / 'COMPLETE.json')
    if (r['plan_id'], r['source'], r['steps'], r['source_seed']) != (
            p['plan_id'], name, p['source_steps'], p['source_seed']):
        raise RuntimeError('Wrong source receipt: ' + name)
    for key, filename in [('checkpoint_sha256','source.pt'),
                          ('history_sha256','history.json'),('valid_sha256','valid.json')]:
        if r[key] != sha(d / filename):
            raise RuntimeError('Source artifact changed: ' + filename)
    return r

def transfer_keys(state,mode,retain=False):
    prefixes=['bert.']
    if mode in ('encoder','full'):prefixes += ['lstm.','fusion.','speaker_attention.','reply_attention.','global_attention.']
    if mode=='full':prefixes += ['emotion_linear.','cause_linear.','biaffine.','rope_embedder.']
    if retain:prefixes+=['evidence.']
    return [k for k in state if any(k.startswith(x) for x in prefixes)]

def make_cfg(p,m,allow_cpu=False):
    from src.loader import read_data,build_dict,build_speaker_dict
    if not torch.cuda.is_available() and not allow_cpu:raise RuntimeError('CUDA required')
    cfg=Cfg(yaml.safe_load((ROOT/'src/config.yaml').read_text()));cfg.update(model_name='bert',modality=m,seed=p['seed'],device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),bert_path=p['bert_dir'],dataset_dir=p['data_dir'],padding_mode='corrected',batch_size=p['batch_size'])
    ds={s:read_data(str(Path(cfg.dataset_dir)/(s+'.txt'))) for s in ('train','valid','test')};cfg.label_dict=build_dict(ds['train']);cfg.speaker_dict=build_speaker_dict(ds['train']+ds['valid']+ds['test']);return cfg

def optimizer(model,cfg):
    b=[];h=[];g=[]
    for n,x in model.named_parameters():
        if x.requires_grad:(b if n.startswith('bert.') else g if n.split('.')[0] in ('evidence','group','span_head') else h).append(x)
    groups=[{'params':b,'lr':float(cfg.bert_lr)},{'params':h,'lr':float(cfg.learning_rate)}]
    if g:groups.append({'params':g,'lr':float(cfg.learning_rate)})
    return torch.optim.AdamW(groups,eps=float(cfg.adam_epsilon),weight_decay=float(cfg.weight_decay))

def compare(a,b):
    x,y=flatten(a),flatten(b)
    if a['prediction_sha256']!=b['prediction_sha256'] or any(abs(x[k]-y[k])>1e-7 for k in x):raise RuntimeError('Validation prediction replay mismatch')

def safe_logits(out):
    if not all(torch.isfinite(x).all() for x in out[:3]):raise FloatingPointError('Nonfinite predictions')

@torch.no_grad()
def evaluate(model,loader,cfg,split):
    model.eval();ev=Evaluator(cfg.label_dict);gd=collections.Counter();maxima={};n=0
    for d in loader:
        loss,out,heads=model(**d);safe_logits(out)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite eval loss')
        ev.add(d,out,heads);n+=1
        for k,y in (model.graph_state or {}).items():
            if k.endswith('_max'):maxima[k]=max(maxima.get(k,0.),y)
            else:gd[k]+=y
    if not n:raise RuntimeError('Empty evaluation split')
    r=ev.report(split);r['graph_diagnostics']=dict(gd);r['graph_diagnostics'].update(maxima)
    for k in list(gd):
        if k.startswith('modality_weight_') and k.endswith('_sum'):
            r['graph_diagnostics'][k.replace('_sum','_mean')]=gd[k]/max(1,gd['valid_nodes'])
    # Stage-wise raw pair F1 on the legal subset only. Final official
    # metric keeps all gold and the unchanged original endpoint gate.
    for k,y in list(gd.items()):
        if k.endswith('_sum') and not k.startswith('modality_weight_'):
            r['graph_diagnostics'][k[:-4]+'_per_node']=y/max(1,gd['valid_nodes'])
        if k.startswith('stage') and k.endswith('_pair_tp'):
            prefix=k[:-8];tp=y
            r['graph_diagnostics'][prefix+'_pair_legal_f1']=200*tp/max(1,gd[prefix+'_pair_pred']+gd[prefix+'_pair_gold_legal'])
            for role in ('emotion','cause'):
                r['graph_diagnostics'][prefix+'_'+role+'_accuracy']=100*gd[prefix+'_'+role+'_correct']/max(1,gd['valid_nodes'])
    # Identities, not merely aggregated metrics, enable exact paired diagnostics.
    r['pair_predictions']=[list(x) for x in sorted(ev.p)];r['gold_pairs']=[list(x) for x in sorted(ev.g)];r['pre_gate_predictions']=[list(x) for x in sorted(ev.pre)]
    return r
