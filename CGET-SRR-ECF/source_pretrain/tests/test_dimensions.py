"""CPU pressure check with full native feature dimensions and fake BERT."""
import fixture,torch,gc
from torch import nn
from src.network import HiLoCETL
from src.loader import build_mask
from src.source_data import SourceCollator,tokenize_doc
from run_experiment import optimizer
class WideConfig:
    hidden_size=768;num_attention_heads=12;attention_probs_dropout_prob=.1
class Wide(nn.Module):
    def __init__(self):super().__init__();self.emb=nn.Embedding(100,768);self.proj=nn.Linear(768,768)
    def get_input_embeddings(self):return self.emb
    def forward(self,x,attention_mask=None):return (self.proj(self.emb(x)),)
def main():
    torch.set_num_threads(2);fixture.AC.from_pretrained=staticmethod(lambda *a,**k:WideConfig());fixture.AM.from_pretrained=staticmethod(lambda *a,**k:Wide())
    B,N=4,33;cfg=fixture.config('all');cfg.update(audio_dim=6373,video_dim=4096,hid_size=400,inner_dim=300);tok=fixture.Tok();sp=[[i%2 for i in range(N)] for _ in range(B)];gm,sm,rm=build_mask([N]*B,sp)
    ids=torch.randint(5,100,(B*3,512));idx=[]
    for b in range(B):idx.append([(b*3+j//14,1+(j%14)*36,36+(j%14)*36) for j in range(N)])
    d=dict(input_ids=ids,input_masks=torch.ones_like(ids),indices=idx,utterance_nums=torch.tensor([N]*B),speaker_ids=torch.tensor(sp),labels=torch.randint(0,7,(B,N)),cause_labels=torch.zeros(B,N,dtype=torch.long),pairs=torch.tensor([[[2,0],[7,3],[9,9],[32,31]]]*B),pair_nums=torch.tensor([4]*B),gmasks=gm,smasks=sm,rmasks=rm,doc_ids=list(range(B)),audio_features=torch.randn(B,N,6373),video_features=torch.randn(B,N,4096))
    for v in ('hilo_base','cetl_span_encoder','span_fresh','decoupled'):
        torch.manual_seed(0xC0DE);m=HiLoCETL(cfg,tok,v,128);l,o,_=m(**d);assert torch.isfinite(l);l.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1));print('PASS target dimensions',v,'nonbert',sum(p.numel() for n,p in m.named_parameters() if not n.startswith('bert.')),flush=True);del m,l,o;gc.collect()
    cfg.modality='text';docs=[]
    for b in range(B):
        words=[['token']*96 for _ in range(N)];raw=dict(id=b,lines=[' '.join(x) for x in words],words=words,labels=[0]*32+[4],speakers=sp[b],pairs=[[32,0],[32,31]],known=[True]*N,cause_known=[True]*N,spans=[[32,0,0,95],[32,31,35,90]],groups=[[32,[0,31]]],group_bad=[]);docs.append(tokenize_doc(raw,tok,96))
    x=SourceCollator(cfg,tok)(docs);m=HiLoCETL(cfg,tok,'hilo_stable',128,source=dict(span=True,retain=True,decouple=True,span_weight=.5));l,o,_=m(**x);assert torch.isfinite(l);l.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1));print('PASS source dimensions 4 x 33 x 96 with dual-head evidence',flush=True)
if __name__=='__main__':main()
