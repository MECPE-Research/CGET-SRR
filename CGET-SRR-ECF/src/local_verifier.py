"""Local evidence set verification inspired by BridgeProt, not its LLM implementation.
E-row / C-column, legal candidates only. Gold is used exclusively by losses/audit.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def masks(valid,legal,window,min_context):
    b,n=valid.shape;device=valid.device
    i=torch.arange(n,device=device)[None,:,None]; j=torch.arange(n,device=device)[None,None,:]
    local=legal & ((i-j)>=0) & ((i-j)<=window)
    lengths=valid.sum(-1)[:,None,None]
    lo=(i-window).clamp_min(0).expand(b,-1,-1)
    hi=torch.minimum(i+window+1,lengths)
    # Expand the clipped symmetric span to at least min_context, within the dialogue.
    extra=(min_context-(hi-lo)).clamp_min(0)
    lo=(lo-extra//2).clamp_min(0)
    hi=torch.minimum(torch.maximum(hi,lo+min_context),lengths)
    lo=torch.minimum(lo,(hi-min_context).clamp_min(0))
    context=(j>=lo)&(j<hi)&valid[:,:,None]&valid[:,None,:]
    return local,context


def masked_null_attention(scores, values, mask):
    """scores [...,Q,K], values [...,K,D]. Append zero-score, zero-value null.
    All-invalid queries yield exactly zero; masked keys never contribute.
    """
    logits=scores.float().masked_fill(~mask,float('-inf'))
    p=torch.cat((logits,torch.zeros_like(logits[...,:1])),dim=-1).softmax(-1)[...,:-1].to(values.dtype)
    return p@values,p.sum(-1)


def binary_logits(m):
    return torch.stack((-m*.5,m*.5),-1)


def weighted_risk(m,gold,mask,w,row_mix=0.):
    """Mix empirical weighted CE with mean per-target-row weighted CE.
    Both normalized separately; no gold-dependent routing or inference threshold.
    """
    y=gold.to(m.dtype); coeff=torch.where(gold.bool(),m.new_tensor(w),m.new_tensor(1.))*mask
    loss=F.binary_cross_entropy_with_logits(m,y,reduction='none')*coeff
    den=coeff.sum();emp=loss.sum()/den.clamp_min(1.)
    if not row_mix:return emp
    row_den=coeff.sum(-1);row=(loss.sum(-1)/row_den.clamp_min(1.))
    active=row_den>0
    return (1-row_mix)*emp+row_mix*(row*active).sum()/active.sum().clamp_min(1)


def count_logits_mask(logits, local):
    k=torch.arange(logits.shape[-1],device=logits.device)
    return logits.masked_fill(k>local.sum(-1,keepdim=True),float('-inf'))


def count_risk(logits, gold, local):
    active=local.any(-1)
    if not bool(active.any()):return logits[...,0].sum()*0.
    counts=(gold.bool()&local).sum(-1)
    return F.cross_entropy(logits[active],counts[active])


def proposal_anchors(raw,legal):
    anchors=((raw>0)&legal).any(-1)
    return anchors|(~anchors.any(-1,keepdim=True)&legal.any(-1))


def fuse_margins(raw,verify,local,legal,cfg,epoch):
    # Both raw/verify are in the half-sum (single-head-scale) logit space.
    if cfg.fusion in ('replace','union'):
        checked=local&proposal_anchors(raw,legal)[:,:,None]
        decision=verify if cfg.fusion=='replace' else torch.maximum(raw,verify)
        return torch.where(checked,decision,raw),checked
    if cfg.fusion!='blend':raise ValueError(cfg.fusion)
    strength=cfg.blend*min(1.,(epoch+1)/max(1,cfg.ramp))
    # Confidence gate is detached: a head cannot learn to evade correction by
    # changing its confidence. No hard pre-filter on emotion rows.
    reliability=1.-.75*torch.tanh(raw.detach()/2).abs() if cfg.guard else torch.ones_like(raw)
    delta=cfg.cap*torch.tanh((verify-raw.detach())/cfg.cap)
    return torch.where(local,raw+strength*reliability*delta,raw),local


class LocalSetVerifier(nn.Module):
    def __init__(self,h,cfg):
        super().__init__();self.cfg=cfg;d=cfg.dim;self.d=d
        self.e=nn.Sequential(nn.Linear(h,d),nn.LayerNorm(d),nn.GELU())
        self.c=nn.Sequential(nn.Linear(h,d),nn.LayerNorm(d),nn.GELU())
        self.ctx_k=nn.Linear(h,d,bias=False);self.ctx_v=nn.Linear(h,d,bias=False)
        self.ctx_q=nn.Linear(d,d,bias=False);self.ctx_norm=nn.LayerNorm(d)
        # 4 endpoint interactions, local context, and 15 scalars/probabilities.
        self.pair=nn.Sequential(nn.Linear(5*d+15,d),nn.GELU(),nn.LayerNorm(d),nn.Dropout(cfg.dropout_lsv))
        self.q=nn.Linear(d,d,bias=False);self.k=nn.Linear(d,d,bias=False);self.v=nn.Linear(d,d,bias=False)
        self.set_norm=nn.LayerNorm(d);self.row_q=nn.Linear(d,d,bias=False);self.row_k=nn.Linear(d,d,bias=False)
        self.row_v=nn.Linear(d,d,bias=False)
        self.score=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Dropout(cfg.dropout_lsv),nn.Linear(d,1))
        self.count=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,cfg.window+2)) if cfg.count else None

    def forward(self,h,pre,emo,cause,speakers,valid,legal,b,r,epoch):
        cfg=self.cfg;B,N,_=h.shape;D=self.d
        local,context=masks(valid,legal,cfg.window,cfg.min_context)
        e=self.e(h);c=self.c(h)
        # Local re-reading of the pre-holistic states. Those states still contain
        # bidirectional dialogue context; this is not a causally isolated encoder.
        ctx,ctx_mass=masked_null_attention(self.ctx_q(e)@self.ctx_k(pre).transpose(-1,-2)/math.sqrt(D),self.ctx_v(pre),context)
        ctx=self.ctx_norm(ctx)
        ctx=ctx*valid[...,None]
        E=e[:,:,None,:].expand(-1,-1,N,-1);C=c[:,None,:,:].expand(-1,N,-1,-1)
        bm=(b[...,1]-b[...,0]);rm=(r[...,1]-r[...,0]);raw=(bm+rm)*.5
        with torch.no_grad():
            p=emo.float().softmax(-1);q=cause.float().softmax(-1)[...,1]
            # 7 emotion probabilities of target, cause probs of both endpoints,
            # distance, same-speaker, self, and two head margins + proposal bit.
            ids=torch.arange(N,device=h.device);dist=(ids[:,None]-ids[None,:]).float()/max(1,cfg.window)
            geo=torch.stack((dist.clamp(0,1),torch.zeros_like(dist),(dist==0).float()),-1)[None].expand(B,-1,-1,-1).clone()
            geo[...,1]=(speakers[:,:,None]==speakers[:,None,:]).float()
            seeds=torch.stack((torch.tanh(bm/2),torch.tanh(rm/2),(raw>0).float()),-1)
            if not cfg.seed_features:seeds=torch.zeros_like(seeds)
            extra=torch.cat((p[:,:,None,:].expand(-1,-1,N,-1),q[:,:,None,None].expand(-1,-1,N,1),q[:,None,:,None].expand(-1,N,-1,1),geo,seeds),-1)
        z=self.pair(torch.cat((E,C,E*C,E-C,ctx[:,:,None,:].expand(-1,-1,N,-1),extra.to(h.dtype)),-1))
        z=z*local[...,None]
        if cfg.set_attention:
            # Peer evidence: cause candidates for the SAME emotion row only.
            # Exclude the candidate itself, allow zero/null evidence.
            eye=torch.eye(N,device=h.device,dtype=torch.bool)[None,None]
            peer_mask=local[:,:,:,None]&local[:,:,None,:]&~eye
            peer,peer_mass=masked_null_attention(self.q(z)@self.k(z).transpose(-1,-2)/math.sqrt(D),self.v(z),peer_mask)
            z=self.set_norm(z+peer)*local[...,None]
            row,row_mass=masked_null_attention((self.row_q(e)[:,:,None,:]@self.row_k(z).transpose(-1,-2))/math.sqrt(D),self.row_v(z),local[:,:,None,:])
            row=row.squeeze(-2);row_mass=row_mass.squeeze(-1)
        else:
            row=torch.zeros_like(e);row_mass=torch.zeros_like(valid,dtype=h.dtype);peer_mass=torch.zeros_like(raw)
        verify=self.score(torch.cat((z,row[:,:,None,:].expand(-1,-1,N,-1)),-1)).squeeze(-1)
        counts=None
        if self.count is not None:
            counts=count_logits_mask(self.count(torch.cat((e,row),-1)),local)
            pcount=counts.float().softmax(-1)
            expected=(pcount*torch.arange(counts.shape[-1],device=h.device)).sum(-1)
            denom=local.sum(-1).clamp_min(1)
            # Soft count calibration, never top-k truncation. Stop gradients in
            # the comparison term so the count branch cannot change verifier
            # scores simply to reduce the mismatch penalty.
            predicted=(verify.detach().sigmoid()*local).sum(-1)
            shift=cfg.count_cap*torch.tanh((expected-predicted)/denom*2.)
            verify=verify+shift[...,None]
        fused,checked=fuse_margins(raw,verify,local,legal,cfg,epoch)
        with torch.no_grad():
            denom=local.sum().clamp_min(1);delta=(fused-raw)
            stats=dict(active_pairs=float(local.sum()),checked_pairs=float(checked.sum()),
                       local_rows=float(local.any(-1).sum()),proposal_rows=float(((raw>0)&legal).any(-1).sum()),
                       verify_positive=float(((verify>0)&local).sum()),
                       delta_mean=float((delta*local).sum()/denom),delta_abs=float((delta.abs()*local).sum()/denom),
                       peer_mass=float((peer_mass*local).sum()/denom),
                       context_mass=float((ctx_mass*valid).sum()/valid.sum().clamp_min(1)),
                       row_mass=float((row_mass*valid).sum()/valid.sum().clamp_min(1)))
            if counts is not None:stats['count_expected_mean']=float((expected*valid).sum()/valid.sum().clamp_min(1))
        return fused,verify,local,checked,counts,stats


def canonical_records(pairs):
    """Zero-based legal HiLo pairs -> sorted one-based decision-only records.
    No artificial record/evidence cap; all already decoded pairs are retained.
    """
    grouped={}
    for i,j in pairs:
        if not 0<=j<=i:raise ValueError('Illegal HiLo pair')
        grouped.setdefault(int(i)+1,set()).add(int(j)+1)
    return {'records':[{'emotion_turn':i,'evidence':sorted(grouped[i])} for i in sorted(grouped)]}


def records_to_pairs(records):
    return {(r['emotion_turn']-1,j-1) for r in records['records'] for j in r['evidence']}
