from dataclasses import asdict
import torch
from torch import nn
from src.proposal_model import ProposalHiLo
from src.local_verifier import LocalSetVerifier,weighted_risk,count_risk,binary_logits
from src.query_set_verifier import QuerySetVerifier,EndpointFeedback,project_margin
from qpsv_presets import PRESETS
from presets import get as qget

def gold_matrix(data,legal):
    gold=torch.zeros_like(legal,dtype=torch.long)
    for i,n in enumerate(data['pair_nums']):
        ix=data['pairs'][i,:int(n)]
        if ix.numel():gold[i,ix[:,0],ix[:,1]]=1
    return gold

def detached(p):return {k:v.detach() for k,v in p.items()}

class Attr(dict):
    __getattr__=dict.__getitem__

class QPSV(nn.Module):
    def __init__(self,mother,spec):
        super().__init__();self.mother=mother;self.spec=spec
        h=2*mother.speaker_embedder.embedding_dim;q=mother.cfg.query_dim
        self.global_epoch=0;self.last_stats={};self.last_raw=None;self.last_info=None
        self.frozen=spec.mode not in ('joint','naive')
        self.verifier=None;self.endpoint=None
        if (getattr(spec,'strict_pairwise',False) or getattr(spec,'pair_evidence_dim',0)) and spec.mode!='frozen':
            raise ValueError("New evidence/strict-pairwise interface is restricted to frozen mother training")
        if spec.mode in ('naive','legacy'):
            c=Attr(dim=spec.dim,window=6,min_context=12,set_attention=True,seed_features=True,
                   fusion='blend',guard=False,count=spec.naive_count,count_mix=.15,count_cap=.75,
                   cap=2.,blend=.65,ramp=3,verify_mix=.30,local_share=.5,row_mix=.25,dropout_lsv=.1)
            self.verifier=LocalSetVerifier(h,c)
        elif spec.mode!='reference':
            vcfg=PRESETS[spec.parent] if spec.mode=='endpoint' else spec
            self.verifier=QuerySetVerifier(h,q,vcfg)
        if spec.mode=='endpoint':
            self.endpoint=EndpointFeedback(h,q,spec.dim,spec)
            self.verifier.requires_grad_(False)
        if self.frozen:
            self.mother.requires_grad_(False)
        self.train(True)

    def train(self,mode=True):
        super().train(mode)
        if self.frozen:self.mother.eval()
        if self.endpoint is not None:self.verifier.eval()
        return self

    def export(self,data):
        if self.frozen:
            self.mother.eval()
            with torch.no_grad():loss,out=self.mother(**data)
            p=detached(self.mother.proposal)
        else:
            self.mother.global_epoch=self.global_epoch
            loss,out=self.mother(**data);p=self.mother.proposal
        return p,loss

    def forward_bundle(self,p,data,base_loss=None):
        s=self.spec;raw=p['r']+p['b'];emo=p['emo'];cause=p['cause'];legal=p['legal'];gold=gold_matrix(data,legal)
        self.last_raw=(raw.detach(),emo.detach(),cause.detach(),legal)
        self.last_stats={};self.last_info=None
        if s.mode=='reference':
            # A zero differentiable scalar is sufficient; no trainable weights.
            return raw.sum()*0.,(raw,emo,cause,legal)
        if s.mode in ('naive','legacy'):
            f,v,local,checked,counts,stats=self.verifier(p['h'],p['pre'],emo,cause,p['speakers'],p['valid'],legal,p['b'],p['r'],self.global_epoch)
            final=torch.where(checked[...,None],binary_logits(2*f),raw)
            w=float(self.mother.cfg.loss_weight)
            fr=weighted_risk(f,gold,legal,w)+weighted_risk(f,gold,legal,1.)
            lr=weighted_risk(v,gold,local,w,.25)+weighted_risk(v,gold,local,1.,.25)
            if counts is not None:lr=.85*lr+.30*count_risk(counts,gold,local)
            if s.mode=='naive':
                bl,rl=self.mother.pair_losses
                loss=base_loss-.30*(bl+rl)+.30*(.5*fr+.5*lr)
            else:loss=.5*fr+.5*lr
            self.last_info=dict(scope=checked,local=local,remote=torch.zeros_like(local),counts=counts,final=f,raw=((p['b'][...,1]-p['b'][...,0])+(p['r'][...,1]-p['r'][...,0]))*.5)
            self.last_stats=stats
        else:
            if self.endpoint is not None:
                self.verifier.eval()
                with torch.no_grad():o=self.verifier(p)
                emo,cause=self.endpoint(p,o)
                loss=self.endpoint.objective(emo,cause,data['labels'],data['cause_labels'],p['valid'])
            else:
                o=self.verifier(detached(p) if s.detach_verifier else p)
                loss,self.last_stats=self.verifier.objective(o,gold)
                if s.mode=='joint':loss=base_loss+s.joint_weight*loss
            final=project_margin(raw,o['delta'],o['scope'])
            self.last_info={k:v.detach() if torch.is_tensor(v) else v for k,v in o.items() if k not in ('z','roles','row')}
        with torch.no_grad():
            raw_pred=raw.argmax(-1).eq(1)&legal;y=gold.bool()&legal
            self.last_stats.update(train_count_raw_tp=int((raw_pred&y).sum()),
                train_count_raw_fp=int((raw_pred&~y).sum()),train_count_raw_fn=int((~raw_pred&y).sum()))
            if self.last_info is not None:
                scope=self.last_info['scope']
                self.last_stats.update(train_count_scope_fn=int((scope&~raw_pred&y).sum()),
                    train_count_scope_fp=int((scope&raw_pred&~y).sum()))
        return loss,(final,emo,cause,legal)

    def forward(self,**data):
        p,loss=self.export(data)
        return self.forward_bundle(p,data,loss)

    def small_state(self):
        if not self.frozen:return self.state_dict()
        return {k:v for k,v in self.state_dict().items() if not k.startswith('mother.')}
    def load_small(self,state):
        if not self.frozen:self.load_state_dict(state,strict=True);return
        current=self.state_dict()
        expected={k for k in current if not k.startswith('mother.')}
        if set(state)!=expected:raise RuntimeError('Verifier/endpoint state key mismatch')
        current.update(state);self.load_state_dict(current,strict=True)
