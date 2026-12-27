"""Query-directed multimodal channels (QDCM), inspired by DCCL, not a DCCL reproduction.
All forward features are label-free. Labels enter only supervised objectives.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

QUESTIONS = (
    'Which utterance expresses a non-neutral emotion of its speaker, and what emotion is expressed?',
    'Which utterance contains an event, action, or statement that explains a speaker\'s emotion?',
    'Given this speaker\'s emotional utterance, which utterance explains why the speaker feels this way?',
    'Given this potential cause utterance, which emotional utterance is a response to this cause?',
)
GENERIC_QUESTION = 'Which information in the dialogue is relevant to emotion-cause pair extraction?'
ROLE_QUERY_MAP = {
    "four": (0, 1, 2, 3),
    "dual": (0, 1, 0, 1),
    "no_e": (4, 1, 2, 3),
    "no_c": (0, 4, 2, 3),
    "no_ec": (0, 1, 4, 3),
    "no_ce": (0, 1, 2, 4),
}


def utterance_tokens(hidden, indices, text):
    """Gather actual packed WordPieces, excluding SEP. Empty utterance uses the HiLo text vector."""
    b, n, h = text.shape
    t = max(1, max((end-start for doc in indices for _,start,end in doc), default=1))
    out = hidden.new_zeros(b,n,t,h)
    mask = torch.zeros(b,n,t,dtype=torch.bool,device=hidden.device)
    for i,doc in enumerate(indices):
        for j,(segment,start,end) in enumerate(doc):
            k = end-start
            if k > 0:
                out[i,j,:k] = hidden[segment,start:end]
                mask[i,j,:k] = True
            else:
                out[i,j,0] = text[i,j]
                mask[i,j,0] = True
    return out,mask


def safe_softmax(logits, mask, dim=-1):
    # All-masked padded queries must return exactly zero.
    v = logits.float().masked_fill(~mask, -1e4).softmax(dim=dim)
    v = v*mask.to(v.dtype)
    return (v/v.sum(dim,keepdim=True).clamp_min(1e-12)).to(logits.dtype)


def normalized_evidence(bank,mq,key,mod_type,allowed,mode):
    """Comparable values and cosine scores; no forced use of an absent modality.
    Anchor mode reserves at least half of mass for the task-conditioned text.
    The text candidate is also the fallback/no-extra-evidence alternative.
    """
    bank=F.layer_norm(bank,(bank.shape[-1],))
    if mode=='norm_uniform':
        score=bank[...,0]*0.
    else:
        k=F.normalize(key(bank+mod_type).float(),dim=-1,eps=1e-6)
        q=F.normalize(mq.float(),dim=-1,eps=1e-6)
        score=2.*(k*q.unsqueeze(-2)).sum(-1).clamp(-1.,1.)
    mw=safe_softmax(score,allowed).to(bank.dtype)
    if mode=='anchor':
        auxiliary=.5*mw[...,1:]
        text=(allowed[...,0:1].to(mw.dtype)-auxiliary.sum(-1,keepdim=True))
        mw=torch.cat((text,auxiliary),-1)
    return bank,mw


class TemporalAttention(nn.Module):
    """Query-conditioned global attention with signed relative-position and speaker biases."""
    def __init__(self,d,heads=4,radius=8,dropout=.1):
        super().__init__()
        assert d%heads==0
        self.heads,self.radius,self.dk=heads,radius,d//heads
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.out=nn.Linear(d,d)
        self.distance=nn.Embedding(2*radius+1,heads)
        self.speaker=nn.Embedding(2,heads)
        self.gate=nn.Linear(3*d,d)
        self.norm=nn.LayerNorm(d)
        self.drop=nn.Dropout(dropout)
        nn.init.zeros_(self.distance.weight); nn.init.zeros_(self.speaker.weight)

    def forward(self,x,q,valid,speakers):
        # x [B,4,N,D], q [4,D]; four views share parameters, but not activations.
        b,r,n,d=x.shape
        qq,kk,vv=self.qkv(x).chunk(3,-1)
        def split(v): return v.reshape(b,r,n,self.heads,self.dk).transpose(2,3)
        qq,kk,vv=map(split,(qq,kk,vv))
        score=qq@kk.transpose(-1,-2)/math.sqrt(self.dk)
        idx=torch.arange(n,device=x.device)
        dist=(idx[None,:]-idx[:,None]).clamp(-self.radius,self.radius)+self.radius
        db=self.distance(dist).permute(2,0,1)[None,None]
        sb=self.speaker((speakers[:,:,None]==speakers[:,None,:]).long()).permute(0,3,1,2)[:,None]
        score=score+db+sb
        allowed=valid[:,None,None,:,None]&valid[:,None,None,None,:]
        a=safe_softmax(score,allowed)
        ctx=self.out((a@vv).transpose(2,3).reshape(b,r,n,d))
        q=q[None,:,None,:].expand_as(x)
        g=torch.sigmoid(self.gate(torch.cat((x,ctx,q),-1)))
        return self.norm(x+g*self.drop(ctx))*valid[:,None,:,None]


class QueryChannels(nn.Module):
    """Four task views: EE, CE, EtoC anchor, CtoE anchor.  Shared low-width encoders."""
    def __init__(self, h, tokenizer, mode='natural', d=192, temporal=True,
                 residual=True, cap=.5, dropout=.1, word_attention=True, modality_attention=True,
                 evidence_mode="legacy", cause_scale=1., role_mode="four"):
        super().__init__()
        self.mode,self.temporal,self.residual,self.cap=mode,temporal,residual,cap
        if role_mode not in ROLE_QUERY_MAP:
            raise ValueError("Unknown role_mode: "+str(role_mode))
        if role_mode.startswith("no_") and mode!="natural":
            raise ValueError("Single-role ablation requires natural task queries")
        self.role_mode=role_mode
        self.word_attention=word_attention
        self.modality_attention=modality_attention
        self.evidence_mode=evidence_mode
        self.cause_scale=float(cause_scale)
        if evidence_mode not in ("legacy", "text", "norm_uniform", "cosine", "anchor"):
            raise ValueError(evidence_mode)
        if not 0 < self.cause_scale <= 1: raise ValueError("cause_scale must be in (0,1]")
        self.d=d
        # Fixed natural-language questions; same BERT as dialogue, no external model.
        # Tokenize all five prompts with identical padding across the cohort.
        # Keep four encoder inputs, preserving the original architecture and
        # stochastic workload. M1 retains the original post-encoding sharing.
        enc=tokenizer(list(QUESTIONS)+( [GENERIC_QUESTION] ),
                      padding=True,return_tensors='pt',return_special_tokens_mask=True)
        slots=list(ROLE_QUERY_MAP[role_mode] if role_mode.startswith("no_") else ROLE_QUERY_MAP["four"])
        self.register_buffer('question_ids',enc['input_ids'][slots].long())
        self.register_buffer('question_mask',enc['attention_mask'][slots].long())
        self.register_buffer('question_words',(enc['attention_mask'][slots].bool() & ~enc['special_tokens_mask'][slots].bool()))
        self.query_proj=nn.Linear(h,d)
        self.learned=nn.Parameter(torch.empty(4,d))
        nn.init.normal_(self.learned,std=.02)
        self.base_proj=nn.Sequential(nn.Linear(2*h,d),nn.LayerNorm(d))
        self.word_proj=nn.Linear(h,d)
        self.text_proj=nn.Linear(h,d)
        self.audio_proj=nn.Linear(h,d)
        self.video_proj=nn.Linear(h,d)
        self.word_query=nn.Linear(2*d,d)
        self.mod_key=nn.Linear(d,d,bias=False)
        self.mod_query=nn.Linear(2*d,d)
        self.mod_type=nn.Parameter(torch.zeros(3,d))
        self.combine=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Dropout(dropout),nn.LayerNorm(d))
        self.temporal_block=TemporalAttention(d,dropout=dropout) if temporal else None
        self.output=nn.Sequential(nn.Linear(d*(2 if residual else 1),d),nn.GELU(),nn.Dropout(dropout),nn.Linear(d,2*h))
        nn.init.zeros_(self.output[-1].weight); nn.init.zeros_(self.output[-1].bias)
        self.retrieve=nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(4)])

    def queries(self,bert):
        if self.mode=='learned':
            q=self.learned
        else:
            x=bert(self.question_ids,attention_mask=self.question_mask)[0]
            w=self.question_words.to(x.dtype)
            pooled=(x*w.unsqueeze(-1)).sum(1)/w.sum(1,keepdim=True).clamp_min(1)
            q=self.query_proj(pooled)
            if self.mode=='shared':
                q=q.mean(0,keepdim=True).expand(4,-1)
            elif self.mode!='natural':
                raise ValueError(self.mode)
        # M1: EC and CE reuse E and C, including learnable-query parameters.
        # Four output slots and all downstream heads remain unchanged.
        if self.role_mode=="dual":
            q=q[[0,1,0,1]]
        return q

    def forward(self,bert,base,words,word_mask,text,audio,video,valid,speakers,present):
        b,n,_=base.shape
        q=self.queries(bert)
        base_d=self.base_proj(base)[:,None].expand(-1,4,-1,-1)
        q_full=q[None,:,None,:].expand(b,-1,n,-1)
        query_input=torch.cat((base_d,q_full),-1)
        if self.word_attention:
            wk=self.word_proj(words)
            wq=self.word_query(query_input)
            score=torch.einsum('brnd,bntd->brnt',wq,wk)/math.sqrt(self.d)
            weights=safe_softmax(score,word_mask[:,None])
            te=torch.einsum('brnt,bntd->brnd',weights,wk)
        else:
            te=self.text_proj(text)[:,None].expand(-1,4,-1,-1)
        au=self.audio_proj(audio)[:,None].expand_as(te)
        vi=self.video_proj(video)[:,None].expand_as(te)
        bank=torch.stack((te,au,vi),-2)
        mq=self.mod_query(query_input)
        score=(self.mod_key(bank+self.mod_type)*mq.unsqueeze(-2)).sum(-1)/math.sqrt(self.d)
        allowed=present[None,None,None,:]&valid[:,None,:,None]
        if self.evidence_mode == 'legacy':
            mw=safe_softmax(score if self.modality_attention else torch.zeros_like(score),allowed)
        elif self.evidence_mode == 'text':
            # Control: extra evidence branch sees only text; HiLo backbone is unchanged.
            text_only=present.new_tensor([True,False,False])
            mw=safe_softmax(torch.zeros_like(score),allowed & text_only[None,None,None,:])
        else:
            bank,mw=normalized_evidence(bank,mq,self.mod_key,self.mod_type,allowed,self.evidence_mode)
        evidence=(bank*mw.unsqueeze(-1)).sum(-2)
        state=self.combine(torch.cat((base_d,evidence,q_full),-1))*valid[:,None,:,None]
        if self.temporal_block is not None:
            state=self.temporal_block(state,q,valid,speakers)
        fin=torch.cat((state,q_full),-1) if self.residual else state
        delta=self.cap*torch.tanh(self.output(fin))*valid[:,None,:,None]
        if self.cause_scale != 1.:
            # Only Cause detection view (also Biaffine cause operand) is constrained.
            delta=delta*delta.new_tensor([1.,self.cause_scale,1.,1.])[None,:,None,None]
        views=base[:,None]+delta
        return views,state,mw

    def retrieval_scores(self,state):
        e,c,ec,ce=[F.normalize(p(state[:,i]).float(),dim=-1) for i,p in enumerate(self.retrieve)]
        # Both matrices in official [emotion,cause] orientation.
        return ec@c.transpose(-1,-2), e@ce.transpose(-1,-2)


def multi_positive_contrast(scores,gold,legal,tau=.15):
    """Each true cause competes only with negatives, never with other true causes.
    Mean over positive relations per anchor, then anchors. Skip rows with no pos/neg.
    """
    s=scores.float()/tau
    pos=legal&gold.bool(); neg=legal&~gold.bool()
    anchors=pos.any(-1)&neg.any(-1)
    if not anchors.any(): return s.sum()*0.
    neg_lse=torch.logsumexp(s.masked_fill(~neg,-1e4),-1,keepdim=True)
    per=F.softplus(neg_lse-s)*pos.to(s.dtype)
    row=per.sum(-1)/pos.sum(-1).clamp_min(1)
    return row[anchors].mean()


def emotion_contrast(state,labels,valid,tau=.15):
    """Conditional 6-way contrastive geometry, no inverse-frequency reweighting."""
    use=valid&(labels>0)
    z=F.normalize(state[use].float(),dim=-1)
    y=labels[use]
    if z.shape[0]<2: return state.sum()*0.
    legal=~torch.eye(len(y),device=y.device,dtype=torch.bool)
    return multi_positive_contrast(z@z.T,y[:,None]==y[None,:],legal,tau)


def directional_consistency(a,b,legal,tau=.15):
    if not legal.any(): return a.sum()*0.
    p=torch.sigmoid(a[legal].float()/tau).clamp(1e-6,1-1e-6)
    q=torch.sigmoid(b[legal].float()/tau).clamp(1e-6,1-1e-6)
    # Bounded squared difference of directional retrieval probabilities, not pseudo-query MRC.
    return ((p-q)**2).mean()
