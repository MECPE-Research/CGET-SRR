#!/usr/bin/env python
"""Train from local BERT, select on validation only, and test explicitly saved checkpoints."""
import argparse, csv, fcntl, json, os, re, time
from collections import defaultdict
from pathlib import Path
import torch
import yaml
from transformers import AutoTokenizer
from src.tools import set_seed, update_config, load_params_bert
from src.loader import make_supervised_data_module
from src.query_model import QueryHiLo
from src.trainer import MyTrainer
from src.metrics import table2, table4, score_pairs, CATEGORIES
from presets import PRESETS,get

ROOT=Path(__file__).resolve().parent
class Cfg(dict):
    __getattr__=dict.__getitem__
    __setattr__=dict.__setitem__

def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8');tmp.replace(path)

class Audit(MyTrainer):
    def re_init(self):
        super().re_init(); self.typed_p=set();self.typed_g=set();self.emap={};self.gmap={};self.pre=set();self.legal_gold=set();self.modality=[]
    def add_output(self,data,out):
        p0=len(self.preds['ecp']);g0=len(self.golds['ecp']);super().add_output(data,out)
        pred=out[1].argmax(-1).cpu().tolist();gold=data['labels'].cpu().tolist()
        for i,doc in enumerate(data['doc_ids']):
            for j in range(int(data['utterance_nums'][i])):
                self.emap[(doc,j)]=int(pred[i][j]);self.gmap[(doc,j)]=int(gold[i][j])
            for e,c in ((out[0][i].argmax(-1)==1)&out[3][i].bool()).nonzero().cpu().tolist():self.pre.add((doc,e,c))
            for e,c in data['pairs'][i,:int(data['pair_nums'][i])].cpu().tolist():
                if bool(out[3][i,e,c]):self.legal_gold.add((doc,e,c))
        for d,e,c in self.preds['ecp'][p0:]:self.typed_p.add((d,e,c,self.emap[(d,e)]))
        for d,e,c in self.golds['ecp'][g0:]:self.typed_g.add((d,e,c,self.gmap[(d,e)]))
        if 'modality_weights' in self.model.last_stats:self.modality.append(self.model.last_stats['modality_weights'])
    @torch.no_grad()
    def evaluate(self,loader,split):
        self.re_init();self.model.eval()
        for data in loader:
            _,out=self.model(**data); self.add_output(data,out)
        t2=table2(self.preds,self.golds);t4,support=table4(self.typed_p,self.typed_g,self.config.label_dict)
        p=set(self.preds['ecp']);g=set(self.golds['ecp']);miss=g-p
        diag={'mask_fn':len(miss-self.legal_gold),'classifier_fn':len((miss&self.legal_gold)-self.pre),'gate_fn':len(miss&self.pre),'pre_gate':score_pairs(self.pre,g)}
        distance={}
        for name,fn in [('self',lambda e,c:e==c),('past1',lambda e,c:e-c==1),('past2_3',lambda e,c:2<=e-c<=3),('past4plus',lambda e,c:e-c>=4),('future',lambda e,c:e<c)]:
            distance[name]=score_pairs({x for x in p if fn(x[1],x[2])},{x for x in g if fn(x[1],x[2])})
        detail={}
        for k in CATEGORIES:
            k_id=self.config.label_dict[k]; gg={x for x in g if self.gmap[x[:2]]==k_id}; hits=gg&p
            detail[k]={'gold':len(gg),'relation_tp':len(hits),'typed_tp':sum(self.emap[x[:2]]==k_id for x in hits)}
        scores={'split':split,'table2':t2,'table4':t4,'table4_gold_support':support,'tail_macro':(t4['fear']+t4['disgust'])/2,'pair_diagnostics':diag,'distance':distance,'class_diagnostics':detail}
        if self.modality:
            scores['query_modality_weights_batch_mean']=torch.tensor(self.modality).mean(0).tolist()
        return scores

def selection(result,method):
    t=result['table2'];f=result['table4']
    if method=='pair':return t['Pair']['F1']
    return .4*t['Pair']['F1']+.15*t['Emotion']['F1']+.15*t['Cause']['F1']+.15*f['Avg.6']+.10*sum(x['R'] for x in t.values())/3+.05*result['tail_macro']

def save_result(path,result):
    write_json(path,result)
    for key in ('table2','table4'):
        values=result[key]
        with path.with_name(path.stem+'_'+key+'.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f)
            if key=='table2':
                w.writerow(['Task','P','R','F1']);w.writerows([[task]+[d[k] for k in ('P','R','F1')] for task,d in values.items()])
            else:w.writerow(list(values));w.writerow(list(values.values()))

def setup(args,settings):
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None, '', '-1') and not torch.cuda.is_available():
        raise RuntimeError('CUDA_VISIBLE_DEVICES was requested but CUDA is unavailable')
    c=Cfg(yaml.safe_load((ROOT/'src/config.yaml').read_text()))
    c.update(settings);c.device=torch.device(f'cuda:{args.cuda_index}' if torch.cuda.is_available() else 'cpu');c.model_name='bert';c.bert_path='bert-base-cased';c.save_name='unused_{}.pt';c.epoch_size=settings['epochs']
    c=update_config(c);set_seed(c.seed)
    tokenizer=AutoTokenizer.from_pretrained(c.bert_path,padding_side='right',use_fast=False,local_files_only=True)
    # Original loader uses one shared large pickle. Lock creation/read across GPUs.
    with open(Path(c.preprocessed_dir)/'cache.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        tr,va,te,c=make_supervised_data_module(c,tokenizer)
    if c.label_dict.get('neutral')!=0 or len(c.label_dict)!=7:raise ValueError('Original HiLo seven-class neutral=0 protocol required')
    model=QueryHiLo(c,tokenizer).to(c.device)
    return model,c,tr,va,te

def load_checkpoint_model(model, checkpoint, settings):
    """Read new or old state dict; never silently ignore unexpected keys."""
    if checkpoint['settings'] != settings:
        raise RuntimeError('Checkpoint/config mismatch')
    state = checkpoint['model'].copy()
    if hasattr(checkpoint['model'], '_metadata'):
        state._metadata = checkpoint['model']._metadata
    from src.layer import WeightDrop
    legacy = []
    for prefix, module in model.named_modules():
        if not isinstance(module, WeightDrop):
            continue
        p = prefix + '.' if prefix else ''
        for name in module.weights:
            old_key = p + 'module.' + name
            raw_key = p + name + '_raw'
            if old_key in state:
                # Original snapshots were written after eval, when mask == 1.
                # These two tensors must agree. This does not prove that the
                # old torch LSTM cache used the same tensor during training.
                if raw_key not in state or not torch.equal(state[raw_key], state[old_key]):
                    raise RuntimeError('Legacy raw/derived mismatch: ' + old_key)
                del state[old_key]
                legacy.append(old_key)
    model.load_state_dict(state, strict=True)
    model.global_epoch = int(checkpoint['epoch'])
    return legacy


def metric_deltas(expected, actual):
    out = {}
    for task in ('Emotion', 'Cause', 'Pair'):
        for metric in ('P', 'R', 'F1'):
            key = task + '_' + metric
            out[key] = float(actual['table2'][task][metric] - expected['table2'][task][metric])
    for key in expected['table4']:
        out[key] = float(actual['table4'][key] - expected['table4'][key])
    # The discrete Pair counts must match as well as P/R/F1.
    for key in ('TP', 'Pred', 'Gold'):
        if key in expected['table2']['Pair']:
            out['Pair_' + key] = float(actual['table2']['Pair'][key] - expected['table2']['Pair'][key])
    return out


def verify_validation(run_dir, audit, va, checkpoint, settings, legacy,
                      repeat=False):
    expected = json.loads((run_dir/'best_valid.json').read_text())
    history = json.loads((run_dir/'history.json').read_text())
    epoch = int(checkpoint['epoch'])
    if len(history) != settings['epochs'] or [int(x['epoch']) for x in history] != list(range(settings['epochs'])):
        raise RuntimeError('Incomplete or non-contiguous training history')
    if int(expected['checkpoint_epoch']) != epoch:
        raise RuntimeError('Best epoch mismatch')
    history_best = max(history, key=lambda x: x['selection_score'])
    if int(history_best['epoch']) != epoch:
        raise RuntimeError('History best epoch does not match checkpoint')
    if abs(float(history_best['selection_score']) - float(checkpoint['score'])) > 1e-6:
        raise RuntimeError('History/checkpoint score mismatch')
    if any(abs(x)>1e-6 for x in metric_deltas(history_best['valid'],expected).values()):
        raise RuntimeError('History/best_valid mismatch')

    result = audit.evaluate(va, 'valid')
    result['checkpoint_epoch'] = epoch
    changes = metric_deltas(expected, result)
    repeat_changes = {}
    if repeat:
        again = audit.evaluate(va, 'valid')
        repeat_changes = metric_deltas(result, again)
    import math
    ok = all(math.isfinite(v) and abs(v)<=1e-6
             for v in list(changes.values())+list(repeat_changes.values()))
    report = dict(passed=ok, epoch=epoch, legacy_weightdrop_keys=legacy,
                  torch_version=str(torch.__version__), expected=expected,
                  replay=result, deltas=changes, repeat_deltas=repeat_changes)
    write_json(run_dir/'replay_audit.json', report)
    save_result(run_dir/'replay_valid.json', result)
    print('REPLAY', 'PASS' if ok else 'FAIL',
          'epoch', epoch+1, 'legacy_keys', len(legacy),
          'nonzero_deltas', {k:v for k,v in changes.items() if abs(v)>1e-6},
          flush=True)
    if not ok:
        raise RuntimeError('Validation replay drift; see replay_audit.json; original best metrics preserved')
    return result


def run(args):
    os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',args.run_name) or args.run_name in ('.','..'):raise ValueError('unsafe run name')
    run_dir=ROOT/'data/save'/args.run_name
    if args.phase in ('test','replay'):
        settings=json.loads((run_dir/'config.json').read_text())
    else:
        settings={**get(args.variant),'variant':args.variant,'modality':args.modality,'seed':args.seed,'epochs':args.epochs,'selection':args.selection,'padding_mode':args.padding_mode}
    model,c,tr,va,te=setup(args,settings)
    c.target_dir=str(run_dir);audit=Audit(model,c,tr,va,te)
    if args.phase in ('test','replay'):
        if args.phase=='test' and not (run_dir/'COMPLETE.json').is_file():
            raise RuntimeError('Run has not passed validation replay')
        checkpoint=torch.load(run_dir/'best.pt',map_location='cpu')
        legacy=load_checkpoint_model(model,checkpoint,settings)
        result=verify_validation(run_dir,audit,va,checkpoint,settings,legacy,repeat=True)
        if args.phase=='replay':
            # A marker is created only after exact validation verification.
            write_json(run_dir/'COMPLETE.json',{'epoch':checkpoint['epoch'],
                'selection_score':checkpoint['score'],'replay_verified':True,
                'legacy_checkpoint':bool(legacy)})
            return
        result=audit.evaluate(te,'test');result['checkpoint_epoch']=checkpoint['epoch'];save_result(run_dir/'test_result.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2));return
    if args.smoke:
        batch=next(iter(tr));model.train();model.global_epoch=c.contrast_start
        loss,out=model(**batch);loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise RuntimeError('Non-finite smoke gradients')
        if model.channels is not None:
            grad=model.channels.output[-1].weight.grad
            if grad is None or grad.abs().sum()==0:raise RuntimeError('Query residual is disconnected')
        print('SMOKE PASS',float(loss),[tuple(v.shape) for v in out],model.last_stats);return
    run_dir.mkdir(parents=True,exist_ok=False);write_json(run_dir/'config.json',settings)
    c=load_params_bert(c,model,tr)
    best=-float('inf');history=[]
    for ep in range(c.epoch_size):
        model.global_epoch=ep;model.train();s=0.;n=0;diag=defaultdict(list)
        for batch in tr:
            c.optimizer.zero_grad();loss,_=model(**batch)
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss at epoch {ep}')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),c.max_grad_norm);c.optimizer.step()
            s+=loss.item();n+=1
            for key,val in model.last_stats.items():
                if isinstance(val,(float,int)):diag[key].append(val)
        valid=audit.evaluate(va,'valid');sc=selection(valid,c.selection)
        row={'epoch':ep,'train_loss':s/max(n,1),'selection_score':sc,'train_diagnostics':{k:sum(v)/len(v) for k,v in diag.items()},'valid':valid};history.append(row)
        print(f'Epoch {ep+1} loss {row["train_loss"]:.5f} valid selection {sc:.4f} Pair {valid["table2"]["Pair"]["F1"]:.4f} Emotion {valid["table2"]["Emotion"]["F1"]:.4f} Cause {valid["table2"]["Cause"]["F1"]:.4f} Avg6 {valid["table4"]["Avg.6"]:.4f}',flush=True)
        if sc>best:
            best=sc;torch.save({'model':model.state_dict(),'epoch':ep,'settings':settings,'score':sc},run_dir/'best.pt.tmp');(run_dir/'best.pt.tmp').replace(run_dir/'best.pt')
            valid['checkpoint_epoch']=ep;save_result(run_dir/'best_valid.json',valid)
        write_json(run_dir/'history.json',history)
    checkpoint=torch.load(run_dir/'best.pt',map_location='cpu')
    legacy=load_checkpoint_model(model,checkpoint,settings)
    result=verify_validation(run_dir,audit,va,checkpoint,settings,legacy)
    write_json(run_dir/'COMPLETE.json',{'epoch':checkpoint['epoch'],
        'selection_score':checkpoint['score'],'replay_verified':True,
        'legacy_checkpoint':bool(legacy)})
    print('TRAIN VALID COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=PRESETS,default='qdcm');p.add_argument('--modality',choices=['text','text_audio','text_video','all'],default='all');p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=20);p.add_argument('--selection',choices=['pair','balanced'],default='pair');p.add_argument('--padding-mode',choices=['official','corrected'],default='corrected');p.add_argument('--cuda-index',type=int,default=0);p.add_argument('--run-name',default='qdcm_smoke');p.add_argument('--phase',choices=['train','test','replay'],default='train');p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a)
