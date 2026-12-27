"""CETL with the prior corrected native HiLo backbone and unchanged ECF evaluator."""
import torch
from torch import nn
import torch.nn.functional as F
from src.model import TextClassification
from src.presets import PRESETS
from src.evidence import TargetEvidence,GroupEvidence,token_tensor,span_loss

def masked_ce(logits,target,mask,classes=None,weight=None):
    x=logits[mask];y=target[mask];l=F.cross_entropy(x,y,weight=None,reduction='none')
    w=torch.ones_like(l) if classes is None else classes[y]
    if weight is not None:w=w*weight[mask]
    return (l*w).sum()/w.sum().clamp_min(1)

class HiLoCETL(TextClassification):
    def __init__(self,cfg,tok,variant,dim=128,source=None):
        super().__init__(cfg,tok);self.variant=variant;self.source=source;self.options=PRESETS[variant] if source is None else source
        self.active=(0,)+((1,) if cfg.modality in ('text_audio','all') else ())+((2,) if cfg.modality in ('text_video','all') else ())
        d=self.speaker_embedder.embedding_dim;h=2*d;self.evidence=None;self.span_head=None;self.source_probe=None;self.group=None;self.task_probe=None;self.last={};self.graph_state=None
        if self.options.get('span') or self.options.get('retain'):self.evidence=TargetEvidence(h,d,dim,self.options.get('retain',False))
        if source is None and self.options.get('native') and self.evidence is not None:
            raise ValueError('Native symmetric pair path would bypass retained role evidence; not an allowed v2 arm')
        if self.options.get('decouple'):
            if source is None or not (self.options.get('span') and self.options.get('retain')):
                raise ValueError('Decoupling is a source-only dual-head objective')
            self.span_head=TargetEvidence(h,d,dim,False)
            # Same initial Q/K, separate storage and gradients. No copy across
            # independently trained representation spaces.
            self.span_head.query.load_state_dict(self.evidence.query.state_dict())
            self.span_head.key.load_state_dict(self.evidence.key.state_dict())
        if self.options.get('group'):self.group=GroupEvidence(h,dim)
    def features(self,d):
        token=self.bert(d['input_ids'],attention_mask=d['input_masks'])[0];text=self.merge_input(token,d['indices']);N=text.shape[1];valid=torch.arange(N,device=text.device)[None]<d['utterance_nums'][:,None]
        audio=self.audio_linear(d['audio_features']) if 1 in self.active else torch.zeros_like(text);video=self.video_linear(d['video_features']) if 2 in self.active else torch.zeros_like(text)
        speaker=self.speaker_embedder(d['speaker_ids']) if self.source is None else torch.zeros_like(text)
        pre=self.lstm(text+speaker+audio+video,None,d['utterance_nums'].cpu())
        seq=torch.cat((pre,torch.cat((text,text),-1),torch.cat((audio,audio),-1),torch.cat((video,video),-1)),1)
        att=[d[k] for k in ('gmasks','smasks','rmasks')]
        if len(self.active)!=3:
            att=[m.clone() for m in att]
            for m in att:
                if 1 not in self.active:m[:,:,2*N:3*N]=0
                if 2 not in self.active:m[:,:,3*N:4*N]=0
        h=self.fusion(pre,self.build_attention(seq,*att))
        return token,h,valid
    def pair_scores(self,ht,hs):
        b=self.biaffine(ht,hs).permute(0,2,3,1).contiguous()
        def split(x):return self.rope_embedder.dense(x).reshape(*x.shape[:2],2,2*self.cfg.inner_dim).split(self.cfg.inner_dim,-1)
        q,_=split(ht);_,k=split(hs);r=self.rope_embedder.get_ro_embedding(q,k,torch.arange(ht.shape[1],device=ht.device));return b,r
    def forward(self,epoch=1,probe=False,source_step=0,source_total=1,**d):
        self.task_probe=None;self.source_probe=None;token,h,valid=self.features(d);legal,gold=self.get_utt_mask(h,d['utterance_nums'],d['pair_nums'],d['pairs']);legal=legal.bool();ht=hs=h;diag={};scores=None
        if self.evidence is not None:
            tok,tm=token_tensor(token,d['indices']);scores,ht,hs,diag=self.evidence(h,tok,tm,legal,valid)
        e=self.emotion_linear(ht);c=self.cause_linear(hs)
        if self.source is None and self.options.get('native'):
            sim=self.get_kld(e,d['speaker_ids'],d['utterance_nums']);bl,b=self.get_dot_product(h,legal,gold,sim);rl,r=self.rope_embedder.classify_matrix(h,gold,legal,sim)
        else:
            b,r=self.pair_scores(ht,hs)
            if self.source is None:
                bl=masked_ce(b,gold,legal,b.new_tensor([1.,self.cfg.loss_weight]));rl=masked_ce(r,gold,legal)
        aux=h.sum()*0;ls=lg=aux
        if self.source is None:
            el=self.get_emotion(e,d['utterance_nums'],d['labels'],True);cl=self.get_emotion(c,d['utterance_nums'],d['cause_labels'],False)
            rel=bl+rl;loss=el+cl+rel
        else:
            known=d['source_known'];pairmask=legal&known[:,:,None];row_weight=None
            if self.options.get('balance'):
                row_weight=e.new_tensor(self.cfg.source_class_weights)[d['labels'].clamp_min(0)]
            weight=row_weight[:,:,None].expand_as(gold) if row_weight is not None else None
            curriculum=self.options.get('curriculum') and source_step<source_total//3
            if curriculum:pairmask=pairmask&(d['labels']!=0)[:,:,None]
            el=masked_ce(e,d['labels'],valid,e.new_tensor([1.]+[1.5]*6),row_weight);cl=masked_ce(c,d['cause_labels'],valid&d['source_cause_known'],c.new_tensor([1.,1.5]));bl=masked_ce(b,gold,pairmask,b.new_tensor([1.,self.cfg.loss_weight]),weight);rl=masked_ce(r,gold,pairmask,weight=weight);rel=bl+rl
            if self.options.get('span'):
                # Explicit evidence scores NEVER control the implicit pooling.
                supervised_scores=scores
                if self.span_head is not None:
                    supervised_scores,_,_,_=self.span_head(h,tok,tm,legal,valid)
                ls,sd=span_loss(supervised_scores,tm,legal,known&(d['labels']!=0) if curriculum else known,gold,d['span_gold'],d['span_lost'],row_weight);diag.update(sd)
            if self.group is not None:lg,gd=self.group(h,d['group_data'],gold,legal);diag.update(gd)
            extraction=rel+(0 if curriculum else el+cl)
            span_weight=float(self.options.get('span_weight',.5))
            loss=(span_weight*ls if self.options.get('span_only') else extraction+span_weight*ls+.2*lg)
            if probe and self.options.get('span') and self.options.get('retain'):
                self.source_probe=(h,token,extraction,span_weight*ls)
            pp=((b+r).argmax(-1)==1)&pairmask;gg=gold.bool()&pairmask
            diag.update(source_pair_tp=float((pp&gg).sum()),source_pair_pred=float(pp.sum()),source_pair_gold=float(gg.sum()),source_pair_supervised=float(pairmask.sum()),source_emo_correct=float(((e.argmax(-1)==d['labels'])&valid).sum()),source_cause_correct=float(((c.argmax(-1)==d['cause_labels'])&valid&d['source_cause_known']).sum()),source_cause_n=float((valid&d['source_cause_known']).sum()))
        diag.update(valid_nodes=float(valid.sum()),legal_pairs=float(legal.sum()),biaffine_max=float(b.detach().abs().max()),rope_max=float(r.detach().abs().max()))
        self.last=dict(emotion_loss=float(el.detach()),cause_loss=float(cl.detach()),relation_loss=float(rel.detach()),span_loss=float(ls.detach()),group_loss=float(lg.detach()),**diag);self.graph_state=diag if not self.training else None
        if probe and self.source is None:self.task_probe=(h,el,cl,rel)
        return loss,(b+r,e,c,legal),(b,r)

def make_model(cfg,tokenizer,variant,dim=128):return HiLoCETL(cfg,tokenizer,variant,dim)
