"""NT2 controlled tests; run alongside existing test_qdcm.py."""
import importlib.util, sys, unittest, json, tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn as nn
import test_qdcm as oldtest
from src.query_model import QueryHiLo
from src.query_module import normalized_evidence
from presets import get

ROOT=Path(__file__).resolve().parents[1]

def read_original(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class NT2(unittest.TestCase):
    def test_legacy_exact(self):
        backup=ROOT/'.qdcm_nt2_backup'
        om=read_original('old_query_module',backup/'src/query_module.py')
        with patch.dict(sys.modules,{'src.query_module':om}):
            old=read_original('old_query_model',backup/'src/query_model.py')
        for variant in ['base','q_notemporal']:
            for mod in ['text','text_audio','text_video','all']:
                c=oldtest.cfg(variant,mod)
                torch.manual_seed(0xC0DE);a=old.QueryHiLo(c,oldtest.Tokenizer())
                torch.manual_seed(0xC0DE);b=QueryHiLo(c,oldtest.Tokenizer())
                self.assertEqual(list(a.state_dict()),list(b.state_dict()))
                self.assertTrue(all(torch.equal(x,b.state_dict()[k]) for k,x in a.state_dict().items()))
                # Nonzero residual, rather than zero-init-only equivalence.
                if a.channels is not None:
                    with torch.no_grad():a.channels.output[-1].weight.normal_(std=.03);b.load_state_dict(a.state_dict())
                data=oldtest.batch()
                a.train();b.train();a.global_epoch=b.global_epoch=5
                torch.manual_seed(11);la,oa=a(**data)
                torch.manual_seed(11);lb,ob=b(**data)
                self.assertTrue(torch.equal(la,lb));self.assertTrue(all(torch.equal(x,y) for x,y in zip(oa,ob)))
                la.backward();lb.backward()
                for (k,x),(j,y) in zip(a.named_parameters(),b.named_parameters()):
                    self.assertEqual(k,j)
                    self.assertEqual(x.grad is None,y.grad is None)
                    if x.grad is not None:self.assertTrue(torch.equal(x.grad,y.grad),k)
                a.eval();b.eval()
                with torch.no_grad():
                    la,oa=a(**data);lb,ob=b(**data)
                self.assertTrue(torch.equal(la,lb));self.assertTrue(all(torch.equal(x,y) for x,y in zip(oa,ob)))
    def test_normalized_evidence_scale_and_mask(self):
        x=torch.randn(2,4,3,3,16);q=torch.randn(2,4,3,16);key=nn.Linear(16,16,bias=False);typ=torch.zeros(3,16)
        allowed=torch.tensor([[[[1,1,0],[1,1,1],[0,0,0]]],[[[1,0,0],[1,0,1],[0,0,0]]]],dtype=torch.bool)
        for mode in ['norm_uniform','cosine','anchor']:
            bank,w=normalized_evidence(x,q,key,typ,allowed,mode)
            bank2,w2=normalized_evidence(x*torch.tensor([10.,100.,1000.])[None,None,None,:,None],q,key,typ,allowed,mode)
            self.assertTrue(torch.allclose(w,w2,atol=1e-5));self.assertTrue(torch.allclose(bank,bank2,atol=5e-5))
            self.assertTrue((w.masked_select(~allowed.expand_as(w))==0).all())
            self.assertTrue(torch.allclose(w.sum(-1),allowed.any(-1).float().expand_as(w.sum(-1))))
            if mode=='anchor':self.assertTrue((w[...,0][allowed[...,0].expand_as(w[...,0])]>=.5).all())
    def test_cause_bound(self):
        c=oldtest.cfg('q_nt_causecap');m=QueryHiLo(c,oldtest.Tokenizer()).eval();ch=m.channels
        with torch.no_grad():ch.output[-1].weight.normal_(std=.1);ch.output[-1].bias.fill_(10.)
        valid=torch.tensor([[True,False]])
        base=torch.randn(1,2,16);words=torch.randn(1,2,3,8);wm=torch.ones(1,2,3,dtype=torch.bool);t=torch.randn(1,2,8)
        with torch.no_grad():views,_,_=ch(m.bert,base,words,wm,t,t,t,valid,torch.zeros(1,2,dtype=torch.long),torch.ones(3,dtype=torch.bool))
        d=(views-base[:,None]).abs()
        self.assertLessEqual(float(d[:,1].max()),.250001);self.assertEqual(float(d[:,:,1].max()),0.);self.assertGreater(float(d[:,0].max()),.3)
    def test_new_variants_modalities_and_roundtrip(self):
        for v in ['q_nt_cos','q_nt_anchor','q_nt_v2','q_nt_text','q_nt_normuniform','q_nt_viewcl','q_nt_cross','q_nt_causecap']:
            for mod in ['text','text_audio','text_video','all']:
                with self.subTest(variant=v,modality=mod):
                    c=oldtest.cfg(v,mod);m=QueryHiLo(c,oldtest.Tokenizer());m.global_epoch=5;b=oldtest.batch();opt=torch.optim.AdamW(m.parameters(),lr=.001)
                    for _ in range(2):
                        m.train();opt.zero_grad();loss,_=m(**b);loss.backward();opt.step()
                    self.assertTrue(torch.isfinite(loss));self.assertGreater(float(m.channels.output[-1].weight.grad.abs().sum()),0.)
                    m.eval();_,out=m(**b)
                    b2=dict(b)
                    if mod not in ('text_audio','all'):b2['audio_features']=torch.randn_like(b['audio_features'])*100
                    if mod not in ('text_video','all'):b2['video_features']=torch.randn_like(b['video_features'])*100
                    _,changed=m(**b2);self.assertTrue(all(torch.equal(a,z) for a,z in zip(out,changed)))
                    m2=QueryHiLo(c,oldtest.Tokenizer());m2.load_state_dict(m.state_dict(),strict=True);m2.eval();_,replay=m2(**b)
                    self.assertTrue(all(torch.equal(a,z) for a,z in zip(out,replay)))
    def test_cross_fallback_and_labels(self):
        c=oldtest.cfg('q_nt_cross');m=QueryHiLo(c,oldtest.Tokenizer());m.global_epoch=5;b=oldtest.batch();m.train();loss,_=m(**b);loss.backward();self.assertTrue(torch.isfinite(loss))
        # No valid inter positives, not a NaN and not a spurious contrast term.
        b['pairs']=torch.tensor([[[1,1],[2,2]],[[1,1],[-100,-100]]]);m.zero_grad();loss,_=m(**b);loss.backward()
        self.assertEqual(m.last_stats['cross_ec_active'],0.);self.assertEqual(m.last_stats['cross_ce_active'],0.)
        self.assertTrue(torch.isfinite(loss))
        m.eval();_,a=m(**b);b['labels']=torch.tensor([[2,1,3],[4,6,-100]]);_,z=m(**b);self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,z)))

if __name__=='__main__':unittest.main(verbosity=2)
