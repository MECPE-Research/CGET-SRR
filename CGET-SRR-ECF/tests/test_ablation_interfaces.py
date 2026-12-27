"""Synthetic interface checks only. Never report these tensors as ECF results."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataclasses import replace
import torch
from torch import nn
from qpsv_presets import PRESETS
from src.query_module import QueryChannels
from src.query_set_verifier import QuerySetVerifier

torch.set_num_threads(1)

class Tokenizer:
    def __call__(self, qs, **kw):
        a=torch.tensor([[1,3+i,11+i,2] for i in range(len(qs))])
        return {'input_ids':a,'attention_mask':torch.ones_like(a),
                'special_tokens_mask':torch.tensor([[1,0,0,1]]).repeat(len(qs),1)}

class TinyBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(128,8)
    def forward(self,ids,attention_mask=None):
        return (self.emb(ids),)

def bundle():
    torch.manual_seed(19)
    b,n,h,q,d=2,5,16,12,8
    valid=torch.tensor([[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
    legal=valid[:,:,None]&valid[:,None,:]&torch.ones(n,n,dtype=torch.bool).tril()
    return dict(h=torch.randn(b,n,h),pre=torch.randn(b,n,h),
                views=torch.randn(b,4,n,h),states=torch.randn(b,4,n,q),
                shared_state=torch.randn(b,n,q),
                a=torch.randn(b,n,n),bret=torch.randn(b,n,n),
                b=torch.randn(b,n,n,2),r=torch.randn(b,n,n,2),
                emo=torch.randn(b,n,7),cause=torch.randn(b,n,2),
                speakers=torch.zeros(b,n,dtype=torch.long),
                valid=valid,legal=legal,pair_evidence=torch.randn(b,n,n,d))

def make(**kw):
    spec=replace(PRESETS['edit'],dim=12,dropout=0.,pair_evidence_dim=8,**kw)
    torch.manual_seed(83)
    m=QuerySetVerifier(16,12,spec).eval()
    # The original zero-initialized action head would make all edit outputs
    # zero and a sensitivity test vacuous. Use nonzero synthetic weights.
    with torch.no_grad():
        m.edit[-1].weight.normal_(std=.3)
        m.edit[-1].bias.fill_(.9)
    return m

class Test(unittest.TestCase):
    def test_dual_natural_queries_and_views(self):
        torch.manual_seed(0xC0DE)
        bert=TinyBert().eval()
        a=QueryChannels(8,Tokenizer(),d=12,temporal=False,evidence_mode='cosine').eval()
        b=QueryChannels(8,Tokenizer(),d=12,temporal=False,evidence_mode='cosine',role_mode='dual').eval()
        a.output[-1].weight.data.normal_(std=.03)
        b.load_state_dict(a.state_dict(),strict=True)
        q=a.queries(bert); qd=b.queries(bert)
        torch.testing.assert_close(qd,q[[0,1,0,1]],rtol=0,atol=0)
        self.assertFalse(torch.equal(q[0],q[2]))
        x=torch.randn(2,5,8); h=torch.randn(2,5,16)
        args=(bert,h,torch.randn(2,5,4,8),torch.ones(2,5,4,dtype=torch.bool),
              x,x,x,torch.ones(2,5,dtype=torch.bool),torch.zeros(2,5,dtype=torch.long),
              torch.ones(3,dtype=torch.bool))
        vv,ss,mw=b(*args)
        torch.testing.assert_close(vv[:,0],vv[:,2]);torch.testing.assert_close(vv[:,1],vv[:,3])
        torch.testing.assert_close(ss[:,0],ss[:,2]);torch.testing.assert_close(ss[:,1],ss[:,3])
        self.assertEqual(tuple(vv.shape),(2,4,5,16))
        self.assertEqual(tuple(mw.shape),(2,4,5,3))
        vv.sum().backward()
        self.assertGreater(b.query_proj.weight.grad.abs().sum().item(),0)

    def test_each_single_role_query_replacement(self):
        from src.query_module import ROLE_QUERY_MAP, QUESTIONS, GENERIC_QUESTION
        torch.manual_seed(0xC0DE)
        bert=TinyBert().eval()
        full=QueryChannels(8,Tokenizer(),d=12,temporal=False,evidence_mode='cosine').eval()
        expected=full.queries(bert)
        full.output[-1].weight.data.normal_(std=.03)
        x=torch.randn(2,5,8);h=torch.randn(2,5,16)
        args=(bert,h,torch.randn(2,5,4,8),torch.ones(2,5,4,dtype=torch.bool),
              x,x,x,torch.ones(2,5,dtype=torch.bool),torch.zeros(2,5,dtype=torch.long),
              torch.ones(3,dtype=torch.bool))
        fv,fs,fm=full(*args)
        generic=None
        for slot,mode in enumerate(('no_e','no_c','no_ec','no_ce')):
            with self.subTest(mode=mode):
                torch.manual_seed(19)
                m=QueryChannels(8,Tokenizer(),d=12,temporal=False,
                                evidence_mode='cosine',role_mode=mode).eval()
                # Match all trainable parameters without overwriting the
                # configuration-specific question buffers.
                with torch.no_grad():
                    for k,param in m.named_parameters():
                        param.copy_(dict(full.named_parameters())[k])
                q=m.queries(bert)
                keep=[i for i in range(4) if i!=slot]
                torch.testing.assert_close(q[keep],expected[keep],rtol=0,atol=0)
                self.assertFalse(torch.equal(q[slot],expected[slot]))
                if generic is None:generic=q[slot].detach().clone()
                else:torch.testing.assert_close(q[slot],generic,rtol=0,atol=0)
                self.assertEqual(sum(p.numel() for p in m.parameters()),sum(p.numel() for p in full.parameters()))
                mv,ms,mm=m(*args)
                torch.testing.assert_close(mv[:,keep],fv[:,keep])
                torch.testing.assert_close(ms[:,keep],fs[:,keep])
                torch.testing.assert_close(mm[:,keep],fm[:,keep])
                self.assertFalse(torch.allclose(ms[:,slot],fs[:,slot]))
                mv.sum().backward()
                self.assertGreater(m.query_proj.weight.grad.abs().sum().item(),0.)

    def test_dual_learnable_shares_gradients(self):
        m=QueryChannels(8,Tokenizer(),mode='learned',d=12,role_mode='dual')
        m.queries(None).sum().backward()
        torch.testing.assert_close(m.learned.grad[:2],torch.full_like(m.learned.grad[:2],2.))
        self.assertEqual(m.learned.grad[2:].abs().sum().item(),0.)

    def test_strict_pairwise_invariance_and_full_sensitivity(self):
        p=bundle(); changed={k:v.clone() for k,v in p.items()}
        # Perturb a different candidate in the same row and in the same
        # column. Keep the actual target pair, mother context, legality fixed.
        for i,j in [(3,0),(4,1)]:
            changed['b'][0,i,j]=torch.tensor([-6.,6.])
            changed['r'][0,i,j]=torch.tensor([-5.,5.])
            changed['pair_evidence'][0,i,j]+=20
            changed['a'][0,i,j]+=5
            changed['bret'][0,i,j]-=7
        full=make(); m5=make(strict_pairwise=True)
        m5.load_state_dict(full.state_dict(),strict=True)
        f0=full(p); f1=full(changed); d0=m5(p); d1=m5(changed)
        for key in ['actions','delta','final','z']:
            torch.testing.assert_close(d0[key][0,3,1],d1[key][0,3,1],rtol=0,atol=1e-6)
        self.assertGreater((f0['actions'][0,3,1]-f1['actions'][0,3,1]).abs().max().item(),1e-6)
        self.assertEqual(sum(v.numel() for v in full.parameters()),sum(v.numel() for v in m5.parameters()))
        self.assertTrue(torch.equal(f0['scope'],d0['scope']))

    def test_m5_no_cross_pair_gradient(self):
        p=bundle()
        p['pair_evidence'].requires_grad_()
        m=make(strict_pairwise=True)
        out=m(p)['actions'][0,3,1].sum()
        out.backward()
        g=p['pair_evidence'].grad
        self.assertGreater(g[0,3,1].abs().sum().item(),0)
        g[0,3,1]=0
        self.assertLess(g.abs().max().item(),1e-7)

    def test_m6_row_pooling_and_padding(self):
        p=bundle();m=make(shared_pair_evidence=True)
        # Swap evidence vectors within a legal row. Their mean is unchanged.
        x={k:v.clone() for k,v in p.items()}
        x['pair_evidence'][0,3,[0,1]]=p['pair_evidence'][0,3,[1,0]]
        x['pair_evidence'][~p['legal']]=1e6
        a=m(p);b=m(x)
        torch.testing.assert_close(a['actions'],b['actions'],rtol=1e-5,atol=1e-6)
        full=make()
        self.assertGreater((full(p)['actions']-full(x)['actions']).abs().max().item(),1e-6)

    def test_no_silent_evidence_fallback(self):
        m=make();p=bundle();p.pop('pair_evidence')
        with self.assertRaisesRegex(ValueError,'Missing/mismatched real CETL'):
            m(p)

    def test_strict_m5_disallows_leaking_scope_and_count(self):
        for changes in (dict(remote=2),dict(count=True),dict(rank=.1),dict(peers='none'),dict(shared_pair_evidence=True)):
            with self.assertRaises(ValueError):
                make(strict_pairwise=True,**changes)

    def test_loss_finite_and_evidence_gradients(self):
        p=bundle();p['pair_evidence'].requires_grad_()
        for kwargs in ({},{'strict_pairwise':True},{'shared_pair_evidence':True}):
            m=make(**kwargs)
            p['pair_evidence'].grad=None
            y=torch.zeros_like(p['legal'],dtype=torch.long);y[0,3,1]=1
            o=m(p);loss,_=m.objective(o,y)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(p['pair_evidence'].grad).all())
            self.assertGreater(p['pair_evidence'].grad.abs().sum().item(),0)
            self.assertEqual(p['pair_evidence'].grad[~p['legal']].abs().sum().item(),0)

if __name__=='__main__':unittest.main(verbosity=2)
