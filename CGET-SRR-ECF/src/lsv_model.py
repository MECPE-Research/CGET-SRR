"""HiLo with an independent, trainable local cause-set verifier. No previous modules."""
import torch
from src.model import TextClassification
from src.local_verifier import LocalSetVerifier,binary_logits,weighted_risk,count_risk

class LSVHiLo(TextClassification):
    def __init__(self,cfg,tokenizer):
        super().__init__(cfg,tokenizer)
        self.use_audio=cfg.modality in ('text_audio','all')
        self.use_video=cfg.modality in ('text_video','all')
        self.global_epoch=0;self.last_stats={};self.raw_pair=None;self.raw_heads=None;self.refined_heads=None
        self.verifier=LocalSetVerifier(2*self.speaker_embedder.embedding_dim,cfg) if cfg.enabled else None

    def forward(self,**kwargs):
        self.last_stats={};self.raw_pair=None;self.raw_heads=None;self.refined_heads=None;self.local_pair=None;self.local_mask=None;self.checked_mask=None;self.count_scores=None
        ids,imask,lens=[kwargs[k] for k in ('input_ids','input_masks','utterance_nums')]
        labels,clabels,speakers=[kwargs[k] for k in ('labels','cause_labels','speaker_ids')]
        hidden=self.bert(ids,attention_mask=imask)[0]
        text=self.merge_input(hidden,kwargs['indices'])
        audio=self.audio_linear(kwargs['audio_features']) if self.use_audio else torch.zeros_like(text)
        video=self.video_linear(kwargs['video_features']) if self.use_video else torch.zeros_like(text)
        base=self.lstm(text+self.speaker_embedder(speakers)+audio+video,None,lens.cpu())
        n=text.shape[1]
        seq=torch.cat((base,torch.cat((text,text),-1),torch.cat((audio,audio),-1),torch.cat((video,video),-1)),1)
        masks=[kwargs[k] for k in ('gmasks','smasks','rmasks')]
        if not (self.use_audio and self.use_video):
            masks=[m.clone() for m in masks]
            for m in masks:
                if not self.use_audio:m[:,:,2*n:3*n]=0
                if not self.use_video:m[:,:,3*n:4*n]=0
        h=self.fusion(base,self.build_attention(seq,*masks))
        emo,cause=self.emotion_linear(h),self.cause_linear(h)
        el=self.get_emotion(emo,lens,labels,emo=True)
        cl=self.get_emotion(cause,lens,clabels,emo=False)
        legal,gold=self.get_utt_mask(h,lens,kwargs['pair_nums'],kwargs['pairs'])
        sim=self.get_kld(emo,speakers,lens)
        bl,b=self.get_dot_product(h,legal,gold,sim)
        rl,r=self.rope_embedder.classify_matrix(h,gold,legal,sim)
        if not self.training:
            self.raw_pair=(b+r).detach();self.raw_heads=(b.detach(),r.detach());self.refined_heads=self.raw_heads
        if self.verifier is None:
            return rl+el+cl+bl,(r+b,emo,cause,legal)
        valid=torch.arange(n,device=h.device)[None,:]<lens[:,None]
        fused,v,local,checked,counts,stats=self.verifier(h,base,emo,cause,speakers,valid,legal,b,r,self.global_epoch)
        raw=b+r
        # Preserve original sum exactly outside checked scope; centered logits
        # inside carry twice the single-head-scale verifier margin.
        final=torch.where(checked[...,None],binary_logits(2*fused),raw)
        if not self.training:
            self.local_pair=torch.where(local[...,None],binary_logits(2*v),raw).detach()
            self.local_mask=local.detach();self.checked_mask=checked.detach()
            self.count_scores=None if counts is None else counts.detach()
        w=float(self.cfg.loss_weight)
        # Original head loss budget is retained; the replacement budget is
        # split between fused decision CE and local set CE. Counts, if used,
        # consume part of the local budget, rather than adding a new loss.
        fr=weighted_risk(fused,gold,legal,w)+weighted_risk(fused,gold,legal,1.)
        lr=weighted_risk(v,gold,local,w,self.cfg.row_mix)+weighted_risk(v,gold,local,1.,self.cfg.row_mix)
        if counts is not None:
            cr=count_risk(counts,gold,local)
            lr=(1-self.cfg.count_mix)*lr+2*self.cfg.count_mix*cr
            stats['count_loss']=float(cr.detach())
        eta=self.cfg.verify_mix;s=self.cfg.local_share
        loss=el+cl+(1-eta)*(bl+rl)+eta*((1-s)*fr+s*lr)
        self.last_stats=dict(stats,emo_loss=float(el.detach()),cause_loss=float(cl.detach()),raw_b=float(bl.detach()),raw_r=float(rl.detach()),fused_loss=float(fr.detach()),local_loss=float(lr.detach()))
        return loss,(final,emo,cause,legal)
