"""Query-aware, proposal-conditioned set editing. All inference inputs are label-free."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from src.local_verifier import masks,masked_null_attention,weighted_risk,count_logits_mask,count_risk

def margin(p):
    return ((p['b'][...,1]-p['b'][...,0])+(p['r'][...,1]-p['r'][...,0]))*.5

def remote_scope(p,local,raw,k):
    # Union of the two directional shortlists; only negative remote proposals
    # can be recovered. Positive remote proposals are never removed.
    remote=torch.zeros_like(local)
    if k:
        eligible=p['legal'] & ~local & raw.le(0)
        for s in (p['a'],p['bret']):
            ix=s.masked_fill(~eligible,float('-inf')).topk(min(k,s.shape[-1]),dim=-1).indices
            remote.scatter_(-1,ix,True)
        remote=remote&eligible
    return remote

def project_margin(raw_logits,delta,scope):
    # Half-sum delta becomes exactly 2*delta in the final two-class margin.
    return torch.where(scope[...,None],raw_logits+torch.stack((-delta,delta),-1),raw_logits)

def correction_caps(raw,dist,scope,remote,cfg):
    # Stronger recovery support at distance >=2; conservative suppression
    # protects scarce cross-turn positives. Remote additions only.
    rel=1-cfg.guard*torch.tanh(raw.detach().abs()/2)
    add=cfg.cap_add*rel*torch.where(dist>=2,1.25,1.)
    drop=cfg.cap_drop*rel*torch.where(dist>=4,.5,1.)
    return add*scope,drop*scope*~remote

def risk2(m,y,mask,row=.0):
    # Match the actual SUM-logit margin for final decoding.
    return .5*(weighted_risk(m,y,mask,2.,row)+weighted_risk(m,y,mask,1.,row))

def action_risk(logit,target,mask,balance):
    if not mask.any():return logit.sum()*0.
    l=F.binary_cross_entropy_with_logits(logit[mask],target[mask].float(),reduction='none')
    y=target[mask].bool()
    empirical=l.mean()
    if y.any() and (~y).any():
        return (1-balance)*empirical+balance*.5*(l[y].mean()+l[~y].mean())
    return empirical

class QuerySetVerifier(nn.Module):
    def __init__(self,h,q,cfg):
        super().__init__();self.cfg=cfg;d=cfg.dim;self.d=d
        self.strict_pairwise=bool(getattr(cfg,'strict_pairwise',False))
        self.pair_evidence_dim=int(getattr(cfg,'pair_evidence_dim',0))
        self.shared_pair_evidence=bool(getattr(cfg,'shared_pair_evidence',False))
        if self.pair_evidence_dim < 0:
            raise ValueError("negative evidence dimension")
        if self.strict_pairwise and (cfg.count or cfg.remote or cfg.rank or cfg.peers=='none'):
            raise ValueError("Strict M5 requires local scope, no count/rank and active singleton peer path")
        if self.strict_pairwise and self.shared_pair_evidence:
            raise ValueError("Shared evidence pooling reintroduces cross-candidate dependence")
        self.pair_evidence_proj=(nn.Linear(self.pair_evidence_dim,d)
                                 if self.pair_evidence_dim else None)
        # Same capacity for shared/query ablation. High-dimensional classified
        # views and low-dimensional contrastive state are complementary.
        self.view=nn.Linear(h,d);self.state=nn.Linear(q,d)
        self.role_norm=nn.LayerNorm(d)
        self.ctx_q=nn.Linear(2*d,d,bias=False);self.ctx_k=nn.Linear(h,d,bias=False);self.ctx_v=nn.Linear(h,d,bias=False)
        self.direction=nn.ModuleList([nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.LayerNorm(d)) for _ in range(2)])
        # scalar features: emotion7, cause2, margins3, proposal1,
        # geometry3, retrieval2+disagreement1, raw count2 =21.
        self.pair=nn.Sequential(nn.Linear(3*d+21+(d if self.pair_evidence_dim else 0),d),nn.GELU(),nn.LayerNorm(d),nn.Dropout(cfg.dropout))
        self.q=nn.Linear(d,d,bias=False);self.k=nn.Linear(d,d,bias=False);self.v=nn.Linear(d,d,bias=False)
        self.peer=nn.Linear(2*d,d,bias=False);self.norm=nn.LayerNorm(d)
        self.row_q=nn.Linear(d,d,bias=False);self.row_k=nn.Linear(d,d,bias=False);self.row_v=nn.Linear(d,d,bias=False)
        self.count_head=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,cfg.window+2+2*cfg.remote)) if cfg.count else None
        self.edit=nn.Sequential(nn.Linear(2*d+3,d),nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(d,2))
        self.gate=nn.Sequential(nn.Linear(2*d+3,d//2),nn.GELU(),nn.Linear(d//2,1))
        nn.init.zeros_(self.edit[-1].weight);nn.init.zeros_(self.edit[-1].bias)

    def forward(self,p):
        c=self.cfg;d=self.d;raw=margin(p);B,N=raw.shape[:2];legal=p['legal'];valid=p['valid']
        local,context=masks(valid,legal,c.window,12)
        remote=remote_scope(p,local,raw.detach(),c.remote)
        scope=local|remote
        idx=torch.arange(N,device=raw.device)
        dist=(idx[:,None]-idx[None,:])[None].expand(B,-1,-1)
        if c.evidence=='shared':
            vv=p['h'][:,None].expand(-1,4,-1,-1)
            ss=p['shared_state'][:,None].expand(-1,4,-1,-1)
        else:vv=p['views'];ss=p['states']
        roles=self.role_norm(self.view(vv)+self.state(ss))*valid[:,None,:,None]
        E,C,EC,CE=roles.unbind(1)
        ctx,_=masked_null_attention(self.ctx_q(torch.cat((E,EC),-1))@self.ctx_k(p['pre']).transpose(-1,-2)/math.sqrt(d),self.ctx_v(p['pre']),context)
        def direction(x,y,proj):
            x=x[:,:,None,:].expand(-1,-1,N,-1);y=y[:,None,:,:].expand(-1,N,-1,-1)
            return proj(torch.cat((x,y,x*y,x-y),-1))
        u=direction(EC,C,self.direction[0]);v=direction(E,CE,self.direction[1])
        ep=p['emo'].float().softmax(-1);cp=p['cause'].float().softmax(-1)[...,1]
        bm=p['b'][...,1]-p['b'][...,0];rm=p['r'][...,1]-p['r'][...,0]
        a,b=p['a'],p['bret']
        if not c.retrieval:a=torch.zeros_like(a);b=torch.zeros_like(b)
        pos=raw.detach().gt(0)&legal
        rn=pos.sum(-1).float()/legal.sum(-1).clamp_min(1)
        cn=pos.sum(-2).float()/legal.sum(-2).clamp_min(1)
        if self.strict_pairwise:
            # Original peers='none' retained these cross-relation count features.
            rn=torch.zeros_like(rn);cn=torch.zeros_like(cn)
        scal=torch.cat((ep[:,:,None,:].expand(-1,-1,N,-1),
            cp[:,:,None,None].expand(-1,-1,N,1),cp[:,None,:,None].expand(-1,N,-1,1),
            torch.stack((torch.tanh(bm/2),torch.tanh(rm/2),torch.tanh((bm-rm)/2),pos.float(),
              dist.float().clamp(0,12)/12,(p['speakers'][:,:,None]==p['speakers'][:,None,:]).float(),
              dist.eq(0).float(),a,b,(a-b).abs(),rn[:,:,None].expand(-1,-1,N),cn[:,None,:].expand(-1,N,-1)),-1)),-1)
        if c.evidence=='scalar':u=torch.zeros_like(u);v=torch.zeros_like(v);ctx=torch.zeros_like(ctx)
        pair_inputs=[u,v,ctx[:,:,None,:].expand(-1,-1,N,-1),scal.to(u.dtype)]
        if self.pair_evidence_proj is not None:
            # Required real CETL export. No fallback to zeros or simulated evidence.
            ev=p.get('pair_evidence')
            if ev is None or tuple(ev.shape)!=(B,N,N,self.pair_evidence_dim):
                raise ValueError("Missing/mismatched real CETL pair_evidence [B,N,N,D]")
            ev=torch.where(legal[...,None],ev,torch.zeros_like(ev))
            if self.shared_pair_evidence:
                # M6: all candidates in the same emotion row receive one pooled
                # evidence vector. Never use Gold labels or predicted-positive gating.
                ev=(ev.sum(2)/legal.sum(-1).clamp_min(1)[...,None])[:,:,None,:].expand(-1,-1,N,-1)
            pair_inputs.append(self.pair_evidence_proj(ev))
        z=self.pair(torch.cat(pair_inputs,-1))*scope[...,None]
        if c.peers!='none':
            eye=torch.eye(N,device=z.device,dtype=torch.bool)[None,None]
            peer_mask=scope[:,:,:,None]&scope[:,:,None,:]&(eye if self.strict_pairwise else ~eye)
            scores=self.q(z)@self.k(z).transpose(-1,-2)/math.sqrt(d)
            if c.peers=='split':
                x,_=masked_null_attention(scores,self.v(z),peer_mask&pos[:,:,None,:])
                y,_=masked_null_attention(scores,self.v(z),peer_mask&~pos[:,:,None,:])
            else:
                x,_=masked_null_attention(scores,self.v(z),peer_mask);y=torch.zeros_like(x)
            z=self.norm(z+self.peer(torch.cat((x,y),-1)))*scope[...,None]
            if self.strict_pairwise:
                # Singleton null-aware row attention: each relation uses ONLY
                # its own representation and the shared, fixed emotion anchor.
                # Preserve the original row-query/key/value projection capacity.
                one_score=(self.row_q(E)[:,:,None,:]*self.row_k(z)).sum(-1)/math.sqrt(d)
                pair_row=one_score.float().sigmoid().to(z.dtype)[...,None]*self.row_v(z)*scope[...,None]
                row=torch.zeros_like(E)  # not used in strict M5
            else:
                row,_=masked_null_attention(self.row_q(E)[:,:,None,:]@self.row_k(z).transpose(-1,-2)/math.sqrt(d),self.row_v(z),scope[:,:,None,:])
                row=row.squeeze(-2)
        else:row=torch.zeros_like(E)
        counts=None;prior=raw.new_zeros(B,N,3)
        if self.count_head is not None:
            counts=count_logits_mask(self.count_head(torch.cat((E,row),-1)),scope)
            prob=counts.float().softmax(-1);n=scope.sum(-1)
            expected=(prob*torch.arange(prob.shape[-1],device=z.device)).sum(-1)
            entropy=-(prob*prob.clamp_min(1e-12).log()).sum(-1)
            certainty=torch.where(n>0,1-entropy/(n.float()+1).log().clamp_min(1e-6),torch.zeros_like(entropy))
            prior=torch.stack(((expected-(pos&scope).sum(-1))/n.clamp_min(1),certainty,prob[...,0]),-1).detach()
        row_feature=pair_row if self.strict_pairwise else row[:,:,None,:].expand(-1,-1,N,-1)
        features=torch.cat((z,row_feature,prior[:,:,None,:].expand(-1,-1,N,-1)),-1)
        actions=self.edit(features);gate=self.gate(features).squeeze(-1).sigmoid()
        ca,cd=correction_caps(raw,dist,scope,remote,c)
        # Hard proposal membership is detached; only legal evidence participates.
        if c.decision=='edit':
            delta=torch.where(pos,-cd*gate*actions[...,1].tanh().clamp_min(0),ca*gate*actions[...,0].tanh().clamp_min(0))
        elif c.decision=='direct':
            diff=actions[...,0]-raw.detach()
            delta=torch.where(diff>=0,ca,cd)*gate*torch.tanh(diff/2)
        elif c.decision=='calibrate':
            v=actions[...,0];delta=torch.where(v>=0,ca,cd)*gate*v.tanh()
        else:raise ValueError(c.decision)
        delta=delta*scope
        final=raw+delta
        return dict(raw=raw,final=final,scope=scope,local=local,remote=remote,actions=actions,counts=counts,
                    delta=delta,z=z,row=row,roles=roles,add_cap=ca,drop_cap=cd)

    def objective(self,o,gold):
        c=self.cfg;mask=o['scope'];raw=o['raw'].detach();y=gold.bool()
        # In joint training keep a separate original objective, and learn the
        # correction itself; raw classification logits are not a shortcut.
        final=raw+o['delta']
        fr=risk2(2*final,gold,mask,c.row_mix)
        if c.decision=='edit':
            pos=raw.gt(0)
            ar=action_risk(o['actions'][...,0],y,mask&~pos,c.balance)
            dr=action_risk(o['actions'][...,1],~y,mask&pos,c.balance)
            loss=.5*fr+.25*(ar+dr)
        elif c.decision=='direct':
            ar=risk2(2*o['actions'][...,0],gold,mask,c.row_mix);dr=ar*0
            loss=.5*(fr+ar)
        else:ar=dr=fr*0;loss=fr
        rank=fr*0
        if c.rank:
            pp=mask&y;nn=mask&~y;active=pp.any(-1)&nn.any(-1)
            if active.any():
                lo=final.masked_fill(~pp,float('inf')).min(-1).values
                hi=final.masked_fill(~nn,-float('inf')).max(-1).values
                rank=F.softplus(hi[active]-lo[active]+.2).mean()
            loss=(1-c.rank)*loss+c.rank*rank
        cr=fr*0
        if o['counts'] is not None:
            cr=count_risk(o['counts'],gold,mask);loss=(1-c.count_mix)*loss+c.count_mix*cr
        return loss,dict(final_ce=float(fr.detach()),add_loss=float(ar.detach()),drop_loss=float(dr.detach()),count_loss=float(cr.detach()),rank_loss=float(rank.detach()))

class EndpointFeedback(nn.Module):
    """Separate row/column evidence; pair and mother are frozen in this stage."""
    def __init__(self,h,q,d,cfg):
        super().__init__();self.cfg=cfg
        self.ep=nn.Sequential(nn.Linear(h+q+d+3,d),nn.LayerNorm(d),nn.GELU(),nn.Dropout(.1),nn.Linear(d,7))
        self.cp=nn.Sequential(nn.Linear(h+q+d+3,d),nn.LayerNorm(d),nn.GELU(),nn.Dropout(.1),nn.Linear(d,1))
        for net in (self.ep,self.cp):nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
        if cfg.endpoint=='c':self.ep.requires_grad_(False)
        if cfg.endpoint in ('e','fine'):self.cp.requires_grad_(False)
    def forward(self,p,o):
        mode=self.cfg.endpoint
        m=o['final'].detach();z=o['z'].detach();scope=o['scope'];legal=p['legal']
        # Null-aware pools over rows and columns. Keep global proposal count
        # features so that absence of local evidence isn't interpreted as neutral.
        def pool(axis):
            x=z if axis==-1 else z.transpose(1,2)
            scores=m if axis==-1 else m.transpose(1,2)
            mask=scope if axis==-1 else scope.transpose(1,2)
            lm=legal if axis==-1 else legal.transpose(1,2)
            w=torch.cat((scores.masked_fill(~mask,float('-inf')),torch.zeros_like(scores[...,:1])),-1).softmax(-1)[...,:-1]
            agg=(w[...,None]*x).sum(-2)
            stats=torch.stack((w.sum(-1),(lm&scores.gt(0)).sum(-1).float()/lm.sum(-1).clamp_min(1),
                torch.where(lm.any(-1),scores.masked_fill(~lm,float('-inf')).max(-1).values.tanh(),torch.zeros_like(scores[...,0]))),-1)
            return agg,stats
        a,b=pool(-1);c,d=pool(-2)
        emo=p['emo'];cause=p['cause'];valid=p['valid']
        if mode in ('e','both','fine'):
            change=self.ep(torch.cat((p['views'][:,0],p['states'][:,0],a,b),-1))
            old=emo[...,1:];adjusted=old+.5*change[...,1:].tanh()
            # Exact max anchor (not logsumexp): protects neutral-vs-nonneutral
            # argmax in fine-only mode. Surprise ID can still change the gate.
            fine=adjusted+(old.max(-1,keepdim=True).values-adjusted.max(-1,keepdim=True).values)
            if mode!='fine':fine=fine+.8*change[...,:1].tanh()
            emo=torch.where(valid[...,None],torch.cat((emo[...,:1],fine),-1),emo)
        if mode in ('c','both'):
            ch=.8*self.cp(torch.cat((p['views'][:,1],p['states'][:,1],c,d),-1)).squeeze(-1).tanh()
            cause=torch.where(valid[...,None],cause+torch.stack((-ch/2,ch/2),-1),cause)
        return emo,cause
    def objective(self,emo,cause,labels,clabels,valid):
        m=self.cfg.endpoint;loss=emo.sum()*0.
        if m in ('e','both'):
            loss=loss+F.cross_entropy(emo[valid],labels[valid],weight=emo.new_tensor([1.]+[1.5]*6))
        if m=='fine':
            pos=valid&labels.gt(0)
            if pos.any():
                y=labels[pos]-1;l=F.cross_entropy(emo[pos][:,1:],y,reduction='none')
                means=torch.stack([l[y==i].mean() for i in range(6) if (y==i).any()])
                loss=loss+(1-self.cfg.tail_mix)*l.mean()+self.cfg.tail_mix*means.mean()
        if m in ('c','both'):
            loss=loss+F.cross_entropy(cause[valid],clabels[valid],weight=cause.new_tensor([1.,1.5]))
        return loss
