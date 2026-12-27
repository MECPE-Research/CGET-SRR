import sys,unittest
from pathlib import Path
import torch
import torch.nn.functional as F
import test_qdcm as original
from src.query_model import QueryHiLo
from src.proposal_model import ProposalHiLo
from src.qpsv_model import QPSV,detached
from src.query_set_verifier import margin,remote_scope,project_margin,action_risk,EndpointFeedback
from src.qpsv_audit import FusionAudit,cache_batches,move
from qpsv_presets import PRESETS,MOTHERS

def make(f='cos',v='edit',m='all'):
    torch.manual_seed(0xC0DE)
    cfg=original.cfg(MOTHERS[f],m)
    return QPSV(ProposalHiLo(cfg,original.Tokenizer()),PRESETS[v])

class Tests(unittest.TestCase):
    def test_exact_export_original(self):
        for f,v in MOTHERS.items():
            for m in ('text','text_audio','text_video','all'):
                torch.manual_seed(0xC0DE);a=QueryHiLo(original.cfg(v,m),original.Tokenizer())
                torch.manual_seed(0xC0DE);b=ProposalHiLo(original.cfg(v,m),original.Tokenizer())
                with torch.no_grad():a.channels.output[-1].weight.normal_(std=.02)
                b.load_state_dict(a.state_dict(),strict=True)
                data=original.batch();a.train();b.train();a.global_epoch=b.global_epoch=5
                torch.manual_seed(11);la,oa=a(**data)
                torch.manual_seed(11);lb,ob=b(**data)
                self.assertTrue(torch.equal(la,lb));self.assertTrue(all(torch.equal(x,y) for x,y in zip(oa,ob)))
                la.backward();lb.backward()
                for (k,x),(j,y) in zip(a.named_parameters(),b.named_parameters()):
                    self.assertEqual(k,j);self.assertEqual(x.grad is None,y.grad is None)
                    if x.grad is not None:self.assertTrue(torch.equal(x.grad,y.grad),k)
    def test_all_presets_all_modalities(self):
        for f in MOTHERS:
            for v in PRESETS:
                for m in ('text','text_audio','text_video','all'):
                    model=make(f,v,m);model.global_epoch=4;model.train()
                    loss,out=model(**original.batch())
                    self.assertTrue(torch.isfinite(loss),(f,v,m))
                    if v!='base':
                        loss.backward()
                        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),(f,v,m))
                    if model.frozen:self.assertTrue(all(p.grad is None for p in model.mother.parameters()))
    def test_frozen_updates_and_eval(self):
        m=make();m.train();self.assertFalse(m.mother.training)
        b=original.batch()
        a={k:v.clone() for k,v in m.mother.state_dict().items()}
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01)
        for i in range(3):
            opt.zero_grad();l,_=m(**b);l.backward();opt.step()
        self.assertTrue(all(torch.equal(x,m.mother.state_dict()[k]) for k,x in a.items()))
        m.eval();_,out=m(**b);self.assertTrue(all(torch.equal(x,y) for x,y in zip(out[1:],m.last_raw[1:])))
        p=m.mother.proposal
        self.assertEqual(p['a'].shape,p['legal'].shape)
    def test_label_isolation(self):
        for v in ('edit','edit_count_remote','endpoint_both','naive_set','joint_edit'):
            m=make(v=v);m.eval();b=original.batch();_,a=m(**b)
            b['labels']=torch.tensor([[4,3,1],[2,5,-100]])
            b['cause_labels']=1-b['cause_labels']
            b['pairs']=b['pairs'].flip(-1)
            _,c=m(**b)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,c)),v)
    def test_caps_and_outside(self):
        m=make(v='edit_count_remote');m.eval();b=original.batch()
        with torch.no_grad():
            p,_=m.export(b);o=m.verifier(p)
            self.assertTrue((o['scope']<=p['legal']).all())
            self.assertTrue((o['delta']<=o['add_cap']+1e-7).all())
            self.assertTrue((-o['delta']<=o['drop_cap']+1e-7).all())
            self.assertTrue((o['delta'][~o['scope']]==0).all())
            raw=p['r']+p['b'];out=project_margin(raw,o['delta'],o['scope'])
            self.assertTrue(torch.equal(raw[~o['scope']],out[~o['scope']]))
    def test_remote_topk_and_positive_protection(self):
        n=12;legal=torch.ones(1,n,n,dtype=torch.bool).tril()
        raw=torch.full((1,n,n),-1.);raw[0,11,0]=2
        ids=torch.arange(n);local=legal&((ids[:,None]-ids[None,:])<=6)
        a=torch.randn_like(raw);b=torch.randn_like(raw)
        r=remote_scope(dict(legal=legal,a=a,bret=b),local,raw,2)
        self.assertFalse(r[0,11,0]);self.assertFalse((r&~legal).any())
        self.assertFalse((r&local).any());self.assertTrue((r.sum(-1)<=4).all())
    def test_count_prior_mask_and_empty(self):
        m=make(v='edit_count_remote');m.eval();b=original.batch();p,_=m.export(b);o=m.verifier(p)
        prob=o['counts'].softmax(-1);k=torch.arange(prob.shape[-1])
        self.assertTrue((prob[k.expand_as(prob)>o['scope'].sum(-1,keepdim=True)]==0).all())
        self.assertTrue(torch.isfinite(prob).all())
        z=torch.randn(2,3,requires_grad=True);empty=torch.zeros_like(z,dtype=torch.bool)
        l=action_risk(z,empty,empty,.5);l.backward();self.assertEqual(float(l.detach()),0.)
    def test_query_ablation_matched_capacity(self):
        a=make(v='shared').verifier;b=make(v='query_noret').verifier
        self.assertEqual([(k,tuple(x.shape)) for k,x in a.state_dict().items()],[(k,tuple(x.shape)) for k,x in b.state_dict().items()])
    def test_endpoint_fine_and_parent_frozen(self):
        m=make(v='endpoint_fine');m.train();self.assertFalse(m.verifier.training)
        b=original.batch()
        # Nonzero perturbation: coarse argmax and pair outputs stay intact.
        with torch.no_grad():m.endpoint.ep[-1].weight.normal_(std=.3)
        p,_=m.export(b);o=m.verifier(p);e,c=m.endpoint(p,o)
        self.assertTrue(torch.equal(e.argmax(-1).ne(0),p['emo'].argmax(-1).ne(0)))
        self.assertTrue(torch.equal(c,p['cause']))
        loss,out=m(**b);loss.backward()
        self.assertTrue(all(p.grad is None for p in m.verifier.parameters()))
    def test_cache_and_checkpoint(self):
        m=make(v='edit_count');m.eval();data=original.batch()
        audit=FusionAudit(m,m.mother.cfg,[data],[data],None)
        r=audit.evaluate([data],'valid',details=True)
        cached=cache_batches(m,[data]);a=audit.evaluate(cached,'valid')
        self.assertEqual(r['prediction_sha256'],a['prediction_sha256'])
        n=make(v='edit_count');n.mother.load_state_dict(m.mother.state_dict(),strict=True);n.load_small(m.small_state())
        r2=FusionAudit(n,n.mother.cfg,[data],[data],None).evaluate([data],'valid')
        self.assertEqual(r2['prediction_sha256'],r['prediction_sha256'])
        self.assertFalse(any(k.startswith('mother.') for k in m.small_state()))
    def test_missing_modalities(self):
        for m in ('text','text_audio','text_video'):
            model=make(m=m);model.eval();b=original.batch();_,x=model(**b)
            if m!='text_audio':b['audio_features']+=100
            if m!='text_video':b['video_features']-=100
            _,y=model(**b)
            self.assertTrue(all(torch.equal(a,c) for a,c in zip(x,y)))
if __name__=='__main__':unittest.main(verbosity=2)
