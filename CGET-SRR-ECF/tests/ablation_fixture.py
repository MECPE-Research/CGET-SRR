"""Synthetic test helper; never used by the real training launcher."""
import sys,types,torch
from torch import nn

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(128,8);self.proj=nn.Linear(8,8)
    def forward(self,ids,attention_mask=None):
        x=self.emb(ids)
        if attention_mask is not None:
            m=attention_mask[...,None].to(x.dtype)
            x=x+.2*(x*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
        return (self.proj(x),)
    def get_input_embeddings(self):return self.emb

class Tok:
    cls_token_id=1;sep_token_id=2;pad_token_id=0;unk_token="[UNK]"
    def __call__(self,qs,**kw):
        a=torch.tensor([[1,3+i,11+i,2] for i in range(len(qs))])
        return dict(input_ids=a,attention_mask=torch.ones_like(a),
                    special_tokens_mask=torch.tensor([[1,0,0,1]]).repeat(len(qs),1))
    def tokenize(self,s):return s.split()
    def convert_ids_to_tokens(self,ids):return [str(i) for i in ids]
    def convert_tokens_to_ids(self,words):return [0 if w=="[PAD]" else 1 if w=="[CLS]" else 2 if w=="[SEP]" else 3+sum(map(ord,w))%120 for w in words]

def install():
    f=types.ModuleType("transformers");fu=types.ModuleType("transformers.file_utils")
    f.AutoConfig=types.SimpleNamespace(from_pretrained=lambda *a,**k:types.SimpleNamespace(hidden_size=8,num_attention_heads=2,attention_probs_dropout_prob=.1))
    f.AutoModel=types.SimpleNamespace(from_pretrained=lambda *a,**k:Tiny())
    f.AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**k:Tok())
    f.PreTrainedTokenizer=Tok;f.AdamW=torch.optim.AdamW
    f.get_linear_schedule_with_warmup=lambda *a,**k:None
    fu.ModelOutput=object;f.file_utils=fu
    sys.modules["transformers"]=f;sys.modules["transformers.file_utils"]=fu

def config(Cfg,device="cpu"):
    return Cfg(modality="all",device=torch.device(device),bert_path="synthetic",
               speaker_dict={"a":0,"b":1},label_dict={'neutral':0,'surprise':1,'anger':2,'sadness':3,'joy':4,'disgust':5,'fear':6},
               emo_cat="yes",audio_dim=6,video_dim=5,hid_size=4,inner_dim=4,dropout=.1,loss_weight=2.,alpha=5.,
               bert_lr=1e-3,learning_rate=1e-3,adam_epsilon=1e-7,weight_decay=0.,max_grad_norm=1.,
               total_length=32,source_class_weights=[1.]*7,target_dir="unused",save_name="unused.pt")

def batch():
    from src.loader import build_mask
    g=torch.Generator().manual_seed(11)
    gm,sm,rm=build_mask([3,2],[[0,1,0],[1,0]])
    return dict(input_ids=torch.tensor([[1,3,4,5,2,6,2,7,2],[1,8,2,9,2,0,0,0,0]]),
        input_masks=torch.tensor([[1]*9,[1]*5+[0]*4]),indices=[[(0,1,4),(0,5,6),(0,7,8)],[(1,1,2),(1,3,4)]],
        utterance_nums=torch.tensor([3,2]),pairs=torch.tensor([[[1,0],[2,1]],[[1,0],[-100,-100]]]),
        pair_nums=torch.tensor([2,1]),labels=torch.tensor([[0,4,6],[0,5,-100]]),
        cause_labels=torch.tensor([[1,1,0],[1,0,0]]),doc_ids=[1,2],speaker_ids=torch.tensor([[0,1,0],[1,0,0]]),
        audio_features=torch.randn(2,3,6,generator=g),video_features=torch.randn(2,3,5,generator=g),
        gmasks=gm,smasks=sm,rmasks=rm)
