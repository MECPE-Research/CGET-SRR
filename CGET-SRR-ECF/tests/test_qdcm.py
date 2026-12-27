"""CPU tensor and integration tests. Only the external BERT encoder/tokenizer is stubbed.
The original HiLo model, layer, loader masks and scoring code are used.
"""
import sys,types,unittest,tempfile,json,os,subprocess
from unittest.mock import patch
from pathlib import Path
import torch
import warnings
warnings.filterwarnings("ignore",message="The .grad attribute of a Tensor that is not a leaf Tensor.*")
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(1)

# Small deterministic BERT stand-in (no model download).
fake=types.ModuleType('transformers')
fake.AutoConfig=types.SimpleNamespace(from_pretrained=lambda *a,**kw:types.SimpleNamespace(hidden_size=8,num_attention_heads=2,attention_probs_dropout_prob=.1))
class TinyBert(nn.Module):
    def __init__(self):super().__init__();self.emb=nn.Embedding(128,8)
    def forward(self,ids,attention_mask=None):return (self.emb(ids),)
fake.AutoModel=types.SimpleNamespace(from_pretrained=lambda *a,**kw:TinyBert())
class Tokenizer:
    def __call__(self,qs,**kw):
        a=torch.tensor([[1,3+i,11+i,2] for i in range(len(qs))]);return {'input_ids':a,'attention_mask':torch.ones_like(a),'special_tokens_mask':torch.tensor([[1,0,0,1]]).repeat(len(qs),1)}
    def tokenize(self,s):return s.split()
fake.AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**kw:Tokenizer())
fake.PreTrainedTokenizer=Tokenizer;fake.AdamW=torch.optim.AdamW
fake.get_linear_schedule_with_warmup=lambda *a,**kw:None
file_utils=types.ModuleType('transformers.file_utils');file_utils.ModelOutput=object;fake.file_utils=file_utils
sys.modules['transformers']=fake;sys.modules['transformers.file_utils']=file_utils

from src.query_module import multi_positive_contrast,utterance_tokens,safe_softmax,emotion_contrast
from src.query_model import QueryHiLo
from src.model import TextClassification
from src.loader import pack,build_mask
from presets import get,PRESETS
from run_qdcm import Audit, Cfg, selection

def cfg(v='qdcm',m='all'):
    return Cfg(**get(v),modality=m,query_mode_unused=None,emo_cat='yes',bert_path='unused',speaker_dict={'a':0,'b':1},label_dict={'neutral':0,'surprise':1,'anger':2,'sadness':3,'joy':4,'disgust':5,'fear':6},video_dim=5,audio_dim=6,hid_size=4,dropout=.1,inner_dim=4,loss_weight=2.,alpha=5.,device=torch.device('cpu'),target_dir='unused',save_name='unused_{}.pt')

def batch():
    lens=torch.tensor([3,2]);gm,sm,rm=build_mask([3,2],[[0,1,0],[1,0]])
    return dict(input_ids=torch.tensor([[1,3,4,5,2,6,2,7,2],[1,8,2,9,2,0,0,0,0]]),input_masks=torch.tensor([[1]*9,[1]*5+[0]*4]),indices=[[(0,1,4),(0,5,6),(0,7,8)],[(1,1,2),(1,3,4)]],utterance_nums=lens,pairs=torch.tensor([[[1,0],[2,1]],[[1,0],[-100,-100]]]),pair_nums=torch.tensor([2,1]),labels=torch.tensor([[0,4,6],[0,5,-100]]),cause_labels=torch.tensor([[1,1,0],[1,0,0]]),doc_ids=[1,2],speaker_ids=torch.tensor([[0,1,0],[1,0,0]]),audio_features=torch.randn(2,3,6),video_features=torch.randn(2,3,5),gmasks=gm,smasks=sm,rmasks=rm)

class Test(unittest.TestCase):
    def test_off_is_original(self):
        torch.manual_seed(4);x=TextClassification(cfg('base'),Tokenizer())
        torch.manual_seed(4);y=QueryHiLo(cfg('base'),Tokenizer());b=batch()
        x.eval();y.eval();lx,ox=x(**b);ly,oy=y(**b)
        self.assertTrue(torch.equal(lx,ly));self.assertTrue(all(torch.equal(a,c) for a,c in zip(ox,oy)))
        lx.backward();ly.backward();self.assertTrue(torch.equal(x.biaffine.weight.grad,y.biaffine.weight.grad))
    def test_zero_init_identity(self):
        torch.manual_seed(9);x=QueryHiLo(cfg('base'),Tokenizer());torch.manual_seed(9);y=QueryHiLo(cfg(),Tokenizer());b=batch();x.eval();y.eval()
        a,aa=x(**b);c,cc=y(**b)
        self.assertTrue(torch.allclose(a,c));self.assertTrue(all(torch.allclose(i,j) for i,j in zip(aa,cc)))
    def test_all_presets_finite(self):
        for v in PRESETS:
            with self.subTest(v=v):
                x=QueryHiLo(cfg(v),Tokenizer());x.train();x.global_epoch=5
                l,o=x(**batch());l.backward();self.assertTrue(torch.isfinite(l));self.assertTrue(all(torch.isfinite(p.grad).all() for p in x.parameters() if p.grad is not None))
    def test_modalities(self):
        for mode in ['text','text_audio','text_video','all']:
            x=QueryHiLo(cfg('qdcm',mode),Tokenizer());x.eval();b=batch();x.channels.output[-1].weight.data.normal_(std=.03)
            _,a=x(**b);mw=torch.tensor(x.last_stats['modality_weights']);self.assertTrue(torch.allclose(mw.sum(-1),torch.ones(4)))
            changed=dict(b)
            if mode not in ('text_audio','all'):
                changed['audio_features']=torch.randn_like(b['audio_features'])*100;self.assertTrue((mw[:,1]==0).all())
            if mode not in ('text_video','all'):
                changed['video_features']=torch.randn_like(b['video_features'])*100;self.assertTrue((mw[:,2]==0).all())
            _,c=x(**changed);self.assertTrue(all(torch.equal(i,j) for i,j in zip(a,c)))
    def test_gradient_paths(self):
        x=QueryHiLo(cfg(),Tokenizer());x.global_epoch=5;x.train();l,_=x(**batch());l.backward()
        for p in [x.channels.output[-1].weight,x.channels.query_proj.weight,x.channels.word_query.weight,x.channels.mod_query.weight,x.channels.retrieve[2].weight,x.channels.retrieve[3].weight,x.biaffine.weight,x.rope_embedder.dense.weight,x.bert.emb.weight,x.emotion_linear[-1].weight,x.cause_linear.weight]:
            self.assertIsNotNone(p.grad);self.assertGreater(p.grad.abs().sum().item(),0.)
    def test_labels_not_in_prediction(self):
        x=QueryHiLo(cfg(),Tokenizer());x.channels.output[-1].weight.data.normal_(std=.03);x.eval();b=batch();_,a=x(**b)
        c=dict(b);c['labels']=torch.tensor([[2,1,3],[4,6,-100]]);c['cause_labels']=1-b['cause_labels'];c['pairs']=b['pairs'].flip(-1);_,d=x(**c)
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(a,d)))
    def test_multi_positive(self):
        s=torch.tensor([[2.,1.,-.5,100.]],requires_grad=True);g=torch.tensor([[1,1,0,0]]);m=torch.tensor([[True,True,True,False]])
        l=multi_positive_contrast(s,g,m,1.);l.backward();self.assertLess(s.grad[0,0],0);self.assertLess(s.grad[0,1],0);self.assertGreater(s.grad[0,2],0);self.assertEqual(s.grad[0,3],0)
        self.assertAlmostEqual(multi_positive_contrast(s,g,g.bool(),1.).item(),0)
    def test_token_mask(self):
        h=torch.arange(24.).reshape(1,6,4);text=h[:,:2];w,m=utterance_tokens(h,[[(0,1,3),(0,3,3)]],text);self.assertTrue(torch.equal(w[0,0,:2],h[0,1:3]));self.assertTrue(torch.equal(w[0,1,0],text[0,1]));self.assertFalse(m[0,1,1]);self.assertTrue((safe_softmax(torch.ones(2,3),torch.zeros(2,3,dtype=torch.bool))==0).all())
        r,i=pack([['a b c','d e f']],3,5,Tokenizer(),Cfg(cls='[CLS]',sep='[SEP]'));self.assertTrue(all(len(k)<=5 for k in r))
    def test_query_sensitivity(self):
        x=QueryHiLo(cfg(),Tokenizer());x.eval();x.channels.output[-1].weight.data.normal_(std=.03);b=batch();_,a=x(**b);q=x.channels.question_ids.clone();x.channels.question_ids.copy_(q.flip(0));_,c=x(**b)
        self.assertFalse(torch.equal(a[1],c[1]))
    def test_singleton(self):
        x=QueryHiLo(cfg(),Tokenizer());b=batch();b['utterance_nums']=torch.tensor([1]);b['indices']=[[(0,1,2)]];b['pair_nums']=torch.tensor([0]);b['pairs']=torch.empty(1,0,2,dtype=torch.long);b['doc_ids']=[1]
        for k in ['input_ids','input_masks']:b[k]=b[k][:1]
        for k in ['labels','cause_labels','speaker_ids','audio_features','video_features']:b[k]=b[k][:1,:1]
        for k in ['gmasks','smasks','rmasks']:b[k]=torch.ones(1,4,4,dtype=torch.long)
        x.train();x.global_epoch=5;l,o=x(**b);l.backward();self.assertTrue(torch.isfinite(l))
    def test_runner_valid_only_and_test(self):
        import run_qdcm as runner
        class Forbidden:
            def __iter__(self):raise AssertionError('Test iterator accessed during training')
        b=batch();args=types.SimpleNamespace(variant='qdcm',modality='all',seed=0xC0DE,epochs=2,selection='pair',padding_mode='corrected',cuda_index=0,run_name='toy',phase='train',smoke=False)
        def setup(a,s):
            c=cfg();c.epoch_size=s['epochs'];c.selection=s['selection'];c.max_grad_norm=1.;torch.manual_seed(0xC0DE)
            return QueryHiLo(c,Tokenizer()),c,[b],[b],Forbidden() if a.phase=='train' else [b]
        def optimizer(c,m,tr):c.optimizer=torch.optim.AdamW(m.parameters(),lr=1e-3);return c
        old=os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as d, patch.object(runner,'ROOT',Path(d)), patch.object(runner,'setup',setup), patch.object(runner,'load_params_bert',optimizer):
                runner.run(args);rd=Path(d)/'data/save/toy';self.assertTrue((rd/'COMPLETE.json').is_file());self.assertFalse((rd/'test_result.json').exists());self.assertEqual(len(json.loads((rd/'history.json').read_text())),2)
                args.phase='test';runner.run(args);self.assertTrue((rd/'test_result.json').is_file())
        finally:os.chdir(old)
    def test_suite_dryrun(self):
        root=Path(__file__).resolve().parents[1]
        r=subprocess.run([sys.executable,str(root/'run_suite.py'),'--prefix','testdry','--variants','screen','--modalities','text,text_audio,text_video,all','--dry-run'],capture_output=True,text=True,check=True)
        self.assertIn('Jobs: 32',r.stdout)
    def test_checkpoint_and_metrics(self):
        c=cfg();x=QueryHiLo(c,Tokenizer());b=batch();x.global_epoch=5;x.train();opt=torch.optim.AdamW(x.parameters(),lr=.001);l,_=x(**b);l.backward();opt.step()
        a=Audit(x,c,[b],[b],None);r=a.evaluate([b],'valid');self.assertEqual(len(r['table4']),8);self.assertEqual(len(r['table2']),3);self.assertTrue(0<=selection(r,'balanced')<=100)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pt';torch.save(x.state_dict(),p);y=QueryHiLo(c,Tokenizer());y.load_state_dict(torch.load(p,map_location='cpu'),strict=True);r2=Audit(y,c,[b],[b],None).evaluate([b],'valid');self.assertEqual(r['table2'],r2['table2']);self.assertEqual(r['table4'],r2['table4'])

if __name__=='__main__':unittest.main(verbosity=2)
