"""Target-conditioned token evidence and complete-cause set supervision."""
import torch
from torch import nn
import torch.nn.functional as F
import itertools

def token_tensor(hidden,indices):
    B=len(indices);N=max(map(len,indices));L=max(1,max(z-a for doc in indices for _,a,z in doc));D=hidden.shape[-1]
    # Gather with differentiable indexing. Exclude CLS/SEP and padding.
    dev=hidden.device;block=torch.zeros(B,N,dtype=torch.long,device=dev);start=block.clone();length=block.clone()
    for b,doc in enumerate(indices):
        ix=torch.tensor(doc,device=dev);n=len(doc);block[b,:n]=ix[:,0];start[b,:n]=ix[:,1];length[b,:n]=ix[:,2]-ix[:,1]
    off=torch.arange(L,device=dev);mask=off[None,None,:]<length[...,None];pos=(start[...,None]+off).clamp_max(hidden.shape[1]-1)
    return hidden[block[...,None],pos]*mask[...,None],mask

def masked_mean(x,mask):
    w=mask.to(x.dtype);return (x*w).sum()/w.sum().clamp_min(1)

def span_loss(scores,token_mask,legal,known,gold,span_gold,lost,weight=None):
    available=legal&known[:,:,None]&~lost
    mask=available[...,None]&token_mask[:,None,:,:]
    target=span_gold.bool();pospair=gold.bool()[...,None];bce=F.binary_cross_entropy_with_logits(scores,target.to(scores.dtype),reduction='none')
    if weight is None:weight=torch.ones_like(scores[:,:,0,0])
    weight=weight[:,:,None,None];parts=[];counts=[]
    for m in (mask&pospair&target,mask&pospair&~target,mask&~pospair):
        w=m.to(scores.dtype)*weight;parts.append((bce*w).sum()/w.sum().clamp_min(1));counts.append((w.sum()>0).to(scores.dtype))
    loss=sum(parts)/sum(counts).clamp_min(1)
    p=(scores>0)&mask;g=target&mask
    diag=dict(span_tp=float((p&g).sum()),span_pred=float(p.sum()),span_gold=float(g.sum()),span_supervised_tokens=float(mask.sum()))
    return loss,diag

class Bridge(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.out=nn.Linear(d,h);self.gate=nn.Linear(d,h);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias);nn.init.constant_(self.gate.bias,-1.5)
    def forward(self,h,x,valid):
        rms=h.detach().square().mean(-1,keepdim=True).sqrt().clamp_min(.05)
        return h+.15*rms*self.gate(x).sigmoid()*self.out(x).tanh()*valid[...,None]

class TargetEvidence(nn.Module):
    def __init__(self,h,t,d=128,retain=False):
        super().__init__();self.query=nn.Sequential(nn.Linear(h,d),nn.LayerNorm(d));self.key=nn.Sequential(nn.Linear(t,d),nn.LayerNorm(d));self.d=d;self.retain=retain
        if retain:
            self.value=nn.Linear(t,d);self.target=Bridge(d,h);self.source=Bridge(d,h)
    def forward(self,h,tokens,tm,legal,valid):
        q=self.query(h);k=self.key(tokens);scores=torch.einsum('bid,bjld->bijl',q,k)*(self.d**-.5)
        if not self.retain:return scores,h,h,{}
        mask=legal[...,None]&tm[:,None,:,:];p=scores.sigmoid()*mask
        # No forced unit mass over candidates; both directions may abstain.
        confidence=p.amax(-1).square()*legal
        denom=p.sum(-1,keepdim=True).clamp_min(1e-6)
        z=torch.einsum('bijl,bjld->bijd',p/denom,self.value(tokens))
        w=confidence[...,None];weighted=z*w
        incoming=weighted.sum(2)/(1+w.sum(2));outgoing=weighted.sum(1)/(1+w.sum(1))
        ht=self.target(h,incoming,valid);hs=self.source(h,outgoing,valid)
        diag={'evidence_confidence_sum':float(confidence.detach().sum()),'incoming_mass_sum':float((w.sum(2)/(1+w.sum(2))).detach().sum()),'outgoing_mass_sum':float((w.sum(1)/(1+w.sum(1))).detach().sum())}
        return scores,ht,hs,diag

class GroupEvidence(nn.Module):
    def __init__(self,h,d):
        super().__init__();self.target=nn.Linear(h,d);self.source=nn.Linear(h,d);self.pair=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.LayerNorm(d));self.count=nn.Embedding(9,d);self.head=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,1))
    def forward(self,h,group_data,gold,legal):
        t=self.target(h);s=self.source(h);logits=[];labels=[]
        # Group labels used only for auxiliary supervision. No inference branch.
        for b,(groups,bad) in enumerate(group_data):
            by={}
            for i,g in groups:by.setdefault(i,set()).add(tuple(sorted(set(g))))
            for i,gs in by.items():
                if i in bad:continue
                positives={g for g in gs if g and all(j<=i for j in g)}
                if not positives:continue
                causes=sorted({j for g in positives for j in g});neg=set()
                for g in sorted(positives):
                    if len(g)>1:neg.update(tuple(j for j in g if j!=x) for x in g)
                # Other gold-group unions may be distinct complete groups; don't mark
                # any known positive as negative. Include spurious cause replacements.
                for a,c in itertools.combinations(sorted(positives),2):neg.add(tuple(sorted(set(a)|set(c))))
                wrong=[j for j in range(i+1) if bool(legal[b,i,j]) and not bool(gold[b,i,j])]
                if wrong:
                    j=min(wrong,key=lambda j:(abs(i-j),j));neg.add((j,))
                    for g in sorted(positives):neg.add(tuple(sorted(set(g)|{j})))
                neg=sorted(neg-positives,key=lambda g:(len(g),g))[:max(4,2*len(positives))]
                for y,sets in ((1,sorted(positives)),(0,neg)):
                    for g in sets:
                        if not g:continue
                        u=s[b,list(g)];v=t[b,i].expand_as(u);x=self.pair(torch.cat((u,v,u*v),-1));c=self.count.weight[min(len(g),8)]
                        logits.append(self.head(torch.cat((x.mean(0),x.max(0).values,c),-1)).squeeze(-1));labels.append(y)
        if not logits:return h.sum()*0,{'group_n':0.,'group_correct':0.,'group_pos':0.}
        z=torch.stack(logits);y=z.new_tensor(labels);l=F.binary_cross_entropy_with_logits(z,y,reduction='none');a=y==1;b=~a
        loss=(masked_mean(l,a)+masked_mean(l,b))/((a.any().to(l.dtype)+b.any().to(l.dtype)).clamp_min(1))
        return loss,{'group_n':float(len(labels)),'group_correct':float(((z>0)==a).sum()),'group_pos':float(y.sum())}
