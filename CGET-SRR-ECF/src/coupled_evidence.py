"""CETL-v2's retained implicit evidence, with two explicit granularity controls.
No new independently parameterized evidence network is introduced.
"""
import torch
from src.cetl_evidence import TargetEvidence, token_tensor

class CoupledEvidence(TargetEvidence):
    def __init__(self,h,t,d=128,granularity="token"):
        super().__init__(h,t,d,retain=True)
        if granularity not in ("token","utterance"):
            raise ValueError("Invalid evidence granularity")
        self.granularity=granularity

    def forward(self,h,query_context,tokens,tm,legal,valid):
        # Shared original query projection; only its input changes under M6.
        q=self.query(query_context)
        k=self.key(tokens);v=self.value(tokens)
        if self.granularity=="utterance":
            # M2: average the *projected* valid tokens BEFORE relevance scoring.
            # Keep the original parameters, confidence, and bridge operations.
            m=tm[...,None].to(k.dtype)
            den=m.sum(-2,keepdim=True).clamp_min(1.)
            k=(k*m).sum(-2,keepdim=True)/den
            v=(v*m).sum(-2,keepdim=True)/den
            tm=tm.any(-1,keepdim=True)
        scores=torch.einsum("bid,bjld->bijl",q,k)*(self.d**-.5)
        mask=legal[...,None]&tm[:,None,:,:]
        p=scores.sigmoid()*mask
        confidence=p.amax(-1).square()*legal
        z=torch.einsum("bijl,bjld->bijd",p/p.sum(-1,keepdim=True).clamp_min(1e-6),v)
        w=confidence[...,None]
        weighted=z*w
        incoming=weighted.sum(2)/(1+w.sum(2))
        outgoing=weighted.sum(1)/(1+w.sum(1))
        ht=self.target(h,incoming,valid)
        hs=self.source(h,outgoing,valid)
        # The same weighted pair evidence supports both the residual bridge
        # and the verifier. No Gold-dependent candidate selection.
        return ht,hs,weighted,p,tm,confidence
