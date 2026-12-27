"""Original HiLo backbone plus optional query-conditioned role representations.
No ECIR, BRC, role caches or pretrained experimental heads are used.
"""
import torch
import torch.nn.functional as F
from src.model import TextClassification
from src.coupled_evidence import CoupledEvidence,token_tensor
from src.query_module import (QueryChannels, utterance_tokens, multi_positive_contrast,
                              emotion_contrast, directional_consistency)


class ProposalHiLo(TextClassification):
    def __init__(self,cfg,tokenizer):
        super().__init__(cfg,tokenizer)
        self.use_audio=cfg.modality in ('text_audio','all')
        self.use_video=cfg.modality in ('text_video','all')
        self.query_enabled=cfg.query_mode!='off'
        self.global_epoch=0
        self.last_stats={}
        self.channels=(QueryChannels(self.speaker_embedder.embedding_dim,tokenizer,
                         mode=cfg.query_mode,d=cfg.query_dim,temporal=cfg.temporal,
                         residual=cfg.query_residual,cap=cfg.query_cap,
                         word_attention=cfg.word_attention,modality_attention=cfg.modality_attention,
                         evidence_mode=cfg.get('evidence_mode','legacy'),
                         cause_scale=cfg.get('cause_scale',1.),
                         role_mode=cfg.get('role_mode','four')) if self.query_enabled else None)
        self.evidence=None
        self.collect_evidence=False
        self.last_evidence=None
        if cfg.get('unified_evidence',False):
            if not self.query_enabled or not cfg.directional:
                raise ValueError("Unified model requires the four role interfaces")
            d=self.speaker_embedder.embedding_dim
            self.evidence=CoupledEvidence(2*d,d,int(cfg.evidence_dim),cfg.evidence_granularity)
        self.evidence_coupling=bool(cfg.get('evidence_coupling',True))

    def forward(self,**kwargs):
        self.last_stats={}
        if not self.query_enabled and self.use_audio and self.use_video:
            # Byte-identical original model forward when all modalities and module off.
            return super().forward(**kwargs)
        ids,imask,lens=[kwargs[k] for k in ('input_ids','input_masks','utterance_nums')]
        labels,cause_labels,speaker_ids=[kwargs[k] for k in ('labels','cause_labels','speaker_ids')]
        hidden=self.bert(ids,attention_mask=imask)[0]
        text=self.merge_input(hidden,kwargs['indices'])
        audio=self.audio_linear(kwargs['audio_features']) if self.use_audio else torch.zeros_like(text)
        video=self.video_linear(kwargs['video_features']) if self.use_video else torch.zeros_like(text)
        base=self.lstm(text+self.speaker_embedder(speaker_ids)+audio+video,None,lens.cpu())
        n=text.shape[1]
        seq=torch.cat((base,torch.cat((text,text),-1),torch.cat((audio,audio),-1),torch.cat((video,video),-1)),1)
        masks=[kwargs[k] for k in ('gmasks','smasks','rmasks')]
        if not (self.use_audio and self.use_video):
            masks=[m.clone() for m in masks]
            for m in masks:
                if not self.use_audio: m[:,:,2*n:3*n]=0
                if not self.use_video: m[:,:,3*n:4*n]=0
        h=self.fusion(base,self.build_attention(seq,*masks))
        valid=torch.arange(n,device=h.device)[None,:]<lens[:,None]
        state=None
        if self.channels is not None:
            words,word_mask=utterance_tokens(hidden,kwargs['indices'],text)
            present=torch.tensor([True,self.use_audio,self.use_video],device=h.device)
            views,state,mw=self.channels(self.bert,h,words,word_mask,text,audio,video,valid,speaker_ids,present)
            e,c,ec,ce=views.unbind(1)
            if not self.cfg.directional:
                ec=e; ce=c
            # diagnostic averages only over valid utterances.
            self.last_stats['modality_weights']=(mw.sum((0,2))/valid.sum().clamp_min(1)).detach().cpu().tolist()
            self.last_stats['view_delta_rms']=(views-h[:,None]).detach().square().mean().sqrt().item()
        else:
            e=c=ec=ce=h
        legal,gold=self.get_utt_mask(h,lens,kwargs['pair_nums'],kwargs['pairs'])
        self.last_evidence=None
        pair_evidence=None
        if self.evidence is not None:
            tok,tm=token_tensor(hidden,kwargs['indices'])
            ht,hs,pair_evidence,token_scores,token_mask,confidence=self.evidence(
                h,ec if self.evidence_coupling else h,tok,tm,legal.bool(),valid)
            # The original CETL-v2 Bridge already bounds its residual by .15 RMS.
            # Do not add a second arbitrary scaling hyperparameter.
            de=(ht-h)*valid[...,None];dc=(hs-h)*valid[...,None]
            e=e+de;ec=ec+de;c=c+dc;ce=ce+dc
            views=torch.stack((e,c,ec,ce),1)
            self.last_stats['evidence_delta_rms']=float(torch.stack((de,dc)).detach().square().mean().sqrt())
            self.last_stats['evidence_confidence_mean']=float(confidence.detach().sum()/legal.sum().clamp_min(1))
            if self.collect_evidence:
                self.last_evidence=dict(scores=token_scores.detach(),mask=token_mask.detach(),
                                        confidence=confidence.detach())
        emo=self.emotion_linear(e)
        cau=self.cause_linear(c)
        el=self.get_emotion(emo,lens,labels,emo=True)
        cl=self.get_emotion(cau,lens,cause_labels,emo=False)
        similarity=self.get_kld(emo,speaker_ids,lens)
        # Exactly the original head scoring functions, but with role-specific operands.
        b_logits=self.biaffine(ec,c).permute(0,2,3,1).contiguous()*similarity
        rope=self.rope_embedder
        def project(x): return torch.stack(torch.split(rope.dense(x),self.cfg.inner_dim*2,dim=-1),dim=-2)
        q,_=torch.split(project(e),self.cfg.inner_dim,dim=-1)
        _,k=torch.split(project(ce),self.cfg.inner_dim,dim=-1)
        r_logits=rope.get_ro_embedding(q,k,torch.arange(n,device=h.device))*similarity
        bl=F.cross_entropy(b_logits[legal],gold[legal],weight=h.new_tensor([1.,self.cfg.loss_weight]))
        rl=F.cross_entropy(r_logits[legal],gold[legal],weight=h.new_tensor([1.,1.]))
        loss=el+cl+bl+rl
        # Gold is used only below for training. No gold-based query generation or decoding.
        if state is not None and self.training:
            ramp=min(1.,max(0.,(self.global_epoch-self.cfg.contrast_start+1)/max(1,self.cfg.contrast_ramp)))
            if ramp>0 and (self.cfg.contrast_weight or self.cfg.emotion_contrast_weight or self.cfg.consistency_weight):
                # Optional: contrast the very representations consumed by original heads,
                # using a shared existing projection rather than a new scoring head.
                retrieval_state=(self.channels.base_proj(views)
                                 if self.cfg.get('contrast_view',False) else state)
                a,b=self.channels.retrieval_scores(retrieval_state)
                cm=legal.bool()
                if self.cfg.inter_contrast: cm=cm&~torch.eye(n,dtype=torch.bool,device=h.device)[None]
                if self.cfg.directional:
                    d1=multi_positive_contrast(a,gold,cm,self.cfg.tau)
                    d2=multi_positive_contrast(b.transpose(1,2),gold.transpose(1,2),cm.transpose(1,2),self.cfg.tau)
                else:
                    # no-direction variant: use EE/CE views for both retrieval endpoints.
                    a=F.normalize(self.channels.retrieve[0](state[:,0]).float(),dim=-1)@F.normalize(self.channels.retrieve[1](state[:,1]).float(),dim=-1).transpose(-1,-2)
                    b=a
                    d1=multi_positive_contrast(a,gold,cm,self.cfg.tau)
                    d2=multi_positive_contrast(a.transpose(1,2),gold.transpose(1,2),cm.transpose(1,2),self.cfg.tau)
                cross_mix=float(self.cfg.get('cross_mix',0.))
                if cross_mix:
                    # Preserve overall relation-contrast weight, focus a fraction on
                    # cross-utterance discrimination. Use full loss if no useful anchors.
                    cross=cm&~torch.eye(n,dtype=torch.bool,device=h.device)[None]
                    cp=cross&gold.bool(); cn=cross&~gold.bool()
                    ec_use=(cp.any(-1)&cn.any(-1)).any()
                    ce_use=(cp.any(-2)&cn.any(-2)).any()
                    if ec_use:
                        d1=(1.-cross_mix)*d1+cross_mix*multi_positive_contrast(a,gold,cross,self.cfg.tau)
                    if ce_use:
                        d2=(1.-cross_mix)*d2+cross_mix*multi_positive_contrast(b.transpose(1,2),gold.transpose(1,2),cross.transpose(1,2),self.cfg.tau)
                    self.last_stats.update(cross_ec_active=float(ec_use),cross_ce_active=float(ce_use))
                fine=emotion_contrast(retrieval_state[:,0],labels,valid,self.cfg.tau)
                agree=directional_consistency(a,b,cm,self.cfg.tau)
                loss=loss+ramp*(self.cfg.contrast_weight*(d1+d2)/2+self.cfg.emotion_contrast_weight*fine+self.cfg.consistency_weight*agree)
                self.last_stats.update(contrast_ec=d1.detach().item(),contrast_ce=d2.detach().item(),contrast_emotion=fine.detach().item(),consistency=agree.detach().item(),contrast_ramp=ramp)
        self.last_stats.update(emo_loss=el.detach().item(),cause_loss=cl.detach().item(),biaffine_loss=bl.detach().item(),rope_loss=rl.detach().item())
        # Export evidence from the SAME forward. Nothing here uses Gold.
        # Only the original training objective above consumes supervision.
        if state is not None:
            a_ret,b_ret=self.channels.retrieval_scores(state)
            self.proposal=dict(h=h,pre=base,views=views,states=state,
                shared_state=self.channels.base_proj(h),a=a_ret,bret=b_ret,
                b=b_logits,r=r_logits,emo=emo,cause=cau,
                valid=valid,legal=legal.bool(),speakers=speaker_ids)
            if pair_evidence is not None:
                self.proposal['pair_evidence']=pair_evidence
            self.pair_losses=(bl,rl)
        return loss,(r_logits+b_logits,emo,cau,legal)
