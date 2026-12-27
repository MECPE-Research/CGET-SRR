"""Fixed-update, text-only ECDaily/ECF source training. Checkpoints reused by target jobs."""
import argparse,collections,os,json,math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from src.network import HiLoCETL
from src.source_data import SourceCollator
from src.presets import SOURCES
from src.diagnostics import source_gradient_diagnostics
from run_experiment import source_path,source_receipt,sha,save,seed,make_cfg,optimizer,transfer_keys

def load_jsonl(p):
    with open(p,encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]

class MLMHead(nn.Module):
    def __init__(self,bert):
        super().__init__();emb=bert.get_input_embeddings();d=emb.embedding_dim;self.transform=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d));self.bias=nn.Parameter(torch.zeros(emb.num_embeddings))
    def forward(self,bert,b,tok):
        ids=b['input_ids'];eligible=b['input_masks'].bool()
        for k in tok.all_special_ids:eligible=eligible&(ids!=k)
        m=(torch.rand(ids.shape,device=ids.device)<.15)&eligible
        if not m.any() and eligible.any():m.view(-1)[eligible.view(-1).nonzero()[0]]=True
        x=ids.clone();r=torch.rand(ids.shape,device=ids.device);x[m&(r<.8)]=tok.mask_token_id;rand=m&(r>=.8)&(r<.9);x[rand]=torch.randint(bert.get_input_embeddings().num_embeddings,(int(rand.sum()),),device=ids.device)
        z=bert(x,attention_mask=b['input_masks'])[0][m];target=ids[m]
        logits=F.linear(self.transform(z),bert.get_input_embeddings().weight,self.bias)
        loss=F.cross_entropy(logits,target) if target.numel() else z.sum()*0
        return loss,{'mlm_tokens':float(target.numel()),'mlm_correct':float((logits.argmax(-1)==target).sum())}

def setup_source(p,name,allow_cpu):
    cfg=make_cfg(p,'text',allow_cpu);cfg.seed=p['source_seed'];cfg.batch_size=p['source_batch_size'];cfg.source_class_weights=p['source_class_weights'];tok=AutoTokenizer.from_pretrained(cfg.bert_path,use_fast=False,padding_side='right',local_files_only=True)
    opts=SOURCES[name];seed(cfg.seed);model=HiLoCETL(cfg,tok,'hilo_stable',p['dim'],source=opts).to(cfg.device);mlm=MLMHead(model.bert).to(cfg.device) if opts.get('mlm') else None
    # Same initial random seed and shuffle order for every source arm.
    seed(cfg.seed);train=load_jsonl(Path(p['inputs']['source_train']['path']));valid=None if opts.get('ecf') else load_jsonl(Path(p['inputs']['source_valid']['path']));coll=SourceCollator(cfg,tok)
    a=DataLoader(train,batch_size=cfg.batch_size,shuffle=True,collate_fn=coll,generator=torch.Generator().manual_seed(cfg.seed),num_workers=0)
    b=DataLoader(valid,batch_size=cfg.batch_size,shuffle=False,collate_fn=coll,num_workers=0) if valid is not None else None
    opt=optimizer(model,cfg)
    if mlm is not None:opt.add_param_group({'params':mlm.parameters(),'lr':float(cfg.learning_rate)})
    return model,mlm,opt,tok,a,b,cfg

def forward(model,mlm,tok,b,step,total,probe=False):
    if mlm is not None:return mlm(model.bert,b,tok)
    loss,_,_=model(source_step=step,source_total=total,probe=probe,**b);return loss,model.last

@torch.no_grad()
def evaluate_source(model,mlm,tok,loader,steps,eval_seed):
    if loader is None:return {'note':'ECF extra-step control uses ECF train only; no source validation selection'}
    model.eval();
    if mlm is not None:mlm.eval()
    totals=collections.Counter();n=0;seed(eval_seed)
    for b in loader:
        loss,diag=forward(model,mlm,tok,b,steps,steps);totals.update(diag);totals['loss']+=float(loss);n+=1
    r=dict(totals);r['mean_loss']=r['loss']/max(1,n);r['batches']=n
    for prefix in ('span','source_pair'):
        if prefix+'_tp' in r:r[prefix+'_f1']=200*r[prefix+'_tp']/max(1,r[prefix+'_pred']+r[prefix+'_gold'])
    if 'group_n' in r:r['group_accuracy']=100*r['group_correct']/max(1,r['group_n'])
    if 'mlm_tokens' in r:r['mlm_accuracy']=100*r['mlm_correct']/max(1,r['mlm_tokens'])
    return r

def run(p,name,allow_cpu=False,smoke=False):
    if name not in p['new_sources']:raise ValueError('Only new source arms may be trained; imported weights are read-only')
    path=source_path(p,name);path.mkdir(parents=True,exist_ok=True)
    if not smoke and (path/'COMPLETE.json').exists():source_receipt(p,name);print('SKIP SOURCE',name,flush=True);return
    model,mlm,opt,tok,loader,val,cfg=setup_source(p,name,allow_cpu);model.train()
    if mlm is not None:mlm.train()
    total=2 if smoke else p['source_steps'];step=0;stats=collections.Counter();hist=[];it=iter(loader);maxgrad=0.;params=list(model.parameters())+(list(mlm.parameters()) if mlm is not None else [])
    while step<total:
        try:b=next(it)
        except StopIteration:it=iter(loader);b=next(it)
        opt.zero_grad(set_to_none=True);loss,diag=forward(model,mlm,tok,b,step,total,probe=(step%100==0 or smoke))
        probe_diag=source_gradient_diagnostics(model);diag=dict(diag,**probe_diag)
        if smoke and probe_diag:print('SOURCE GRADIENT PROBE',step+1,probe_diag,flush=True)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite source loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,float(cfg.max_grad_norm))
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite source gradient')
        opt.step();step+=1;stats.update(diag);stats['loss']+=float(loss);maxgrad=max(maxgrad,float(norm))
        if step%100==0 or step==total:
            denom=100 if step%100==0 else step%100
            hist.append(dict(step=step,loss=stats['loss']/denom,diag=dict(stats),max_grad=maxgrad));print('SOURCE',name,step,'/',total,'loss',hist[-1]['loss'],flush=True);stats=collections.Counter();maxgrad=0.
            if not smoke:save(path/'history.json',hist)
    if smoke:
        print('SOURCE SMOKE PASS',name,'loss',float(loss),'grad',float(norm),'peak_mib',torch.cuda.max_memory_allocated()/1048576 if torch.cuda.is_available() else 0,flush=True);return
    report=evaluate_source(model,mlm,tok,val,total,p['source_seed']);save(path/'valid.json',report)
    # Store transferable tensors only, not ECD speaker / fictitious AV weights.
    mode='bert' if mlm is not None else 'full';keys=transfer_keys(model.state_dict(),mode,bool(SOURCES[name].get('retain')))
    state={k:model.state_dict()[k].detach().cpu() for k in keys};tmp=path/'source.tmp';torch.save(dict(plan_id=p['plan_id'],source=name,steps=total,source_seed=p['source_seed'],state=state),tmp);os.replace(tmp,path/'source.pt')
    save(path/'COMPLETE.json',dict(plan_id=p['plan_id'],source=name,steps=total,source_seed=p['source_seed'],checkpoint_sha256=sha(path/'source.pt'),history_sha256=sha(path/'history.json'),valid_sha256=sha(path/'valid.json'),tensors=len(state)));print('SOURCE COMPLETE',name,flush=True)

