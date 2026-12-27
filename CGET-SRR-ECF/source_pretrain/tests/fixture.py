import sys,types,torch
from torch import nn
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
class FakeConfig:
    hidden_size=24;num_attention_heads=4;attention_probs_dropout_prob=.1
class AC:
    @staticmethod
    def from_pretrained(*a,**k):return FakeConfig()
class Tiny(nn.Module):
    def __init__(self):super().__init__();self.emb=nn.Embedding(100,24);self.proj=nn.Linear(24,24)
    def get_input_embeddings(self):return self.emb
    def forward(self,x,attention_mask=None):
        u=self.emb(x);m=attention_mask[...,None].to(u.dtype);ctx=(u*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1);return (self.proj(u+.2*ctx),)
class AM:
    @staticmethod
    def from_pretrained(*a,**k):return Tiny()
class Tok:
    cls_token_id=1;sep_token_id=2;pad_token_id=0;mask_token_id=3;unk_token='[UNK]';all_special_ids=[0,1,2,3,4]
    def tokenize(self,s):
        z=[]
        for w in s.split():z.extend([w[:5],'##'+w[5:]] if len(w)>5 else [w])
        return z
    def convert_tokens_to_ids(self,seq):return [{"[CLS]":1,"[SEP]":2,"[PAD]":0,"[MASK]":3,"[UNK]":4}.get(t,5+sum(map(ord,t))%95) for t in seq]
    @staticmethod
    def from_pretrained(*a,**k):return Tok()
t=types.ModuleType('transformers');fu=types.ModuleType('transformers.file_utils');t.AutoConfig=AC;t.AutoModel=AM;t.AutoTokenizer=Tok;t.AdamW=torch.optim.AdamW;t.get_linear_schedule_with_warmup=lambda *a,**k:None;t.PreTrainedTokenizer=object;fu.ModelOutput=object;sys.modules['transformers']=t;sys.modules['transformers.file_utils']=fu
from run_experiment import Cfg
from src.loader import build_mask
from src.corpus import LABELS

def config(m):return Cfg(modality=m,device=torch.device('cpu'),bert_path='fake',speaker_dict={'a':0,'b':1},emo_cat='yes',audio_dim=9,video_dim=11,hid_size=32,inner_dim=8,dropout=.1,loss_weight=2.,alpha=5.,label_dict=LABELS,bert_lr=1e-5,learning_rate=1e-4,adam_epsilon=1e-7,weight_decay=0.,max_grad_norm=1.,total_length=512,source_class_weights=[.7,1,1.5,1,1,2,3])
def batch():
    torch.manual_seed(19);N=8;ns=[8,3,1];sp=[[0,1,0,1,0,1,0,1],[0,1,0],[0]];gm,sm,rm=build_mask(ns,sp)
    ids=torch.randint(5,90,(3,26));idx=[[(b,1+3*j,3+3*j) for j in range(n)] for b,n in enumerate(ns)]
    lab=torch.tensor([[0,1,2,0,4,5,3,6],[2,0,4,-100,-100,-100,-100,-100],[0,-100,-100,-100,-100,-100,-100,-100]])
    ps=torch.tensor([[[2,0],[4,2],[7,0],[7,6]],[[0,0],[2,1],[-100,-100],[-100,-100]],[[-100,-100]]*4]);cs=torch.zeros_like(lab);cs[0,[0,2,6]]=1;cs[1,[0,1]]=1
    return dict(input_ids=ids,input_masks=torch.ones_like(ids),indices=idx,utterance_nums=torch.tensor(ns),speaker_ids=torch.tensor([x+[0]*(N-len(x)) for x in sp]),pairs=ps,pair_nums=torch.tensor([4,2,0]),labels=lab,cause_labels=cs,audio_features=torch.randn(3,N,9),video_features=torch.randn(3,N,11),gmasks=gm,smasks=sm,rmasks=rm,doc_ids=[1,2,3])
