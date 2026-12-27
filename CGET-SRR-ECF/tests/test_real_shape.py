import argparse,re,sys,zipfile
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.query_set_verifier import QuerySetVerifier,EndpointFeedback,project_margin
from qpsv_presets import PRESETS
def main():
    p=argparse.ArgumentParser();p.add_argument('--hilo-zip');p.add_argument('--train-txt');p.add_argument('--device',default='cpu');a=p.parse_args()
    if a.hilo_zip:
        with zipfile.ZipFile(a.hilo_zip) as z:raw=z.read('hilo-main/data/dataset/train.txt').decode()
    elif a.train_txt:raw=Path(a.train_txt).read_text()
    else:raise ValueError('Provide source train.txt')
    l=raw.splitlines();i=0;docs=[];labels={'neutral':0,'surprise':1,'anger':2,'sadness':3,'joy':4,'disgust':5,'fear':6}
    while i<len(l):
        doc,n=map(int,l[i].split());pairs=[(int(x)-1,int(y)-1) for x,y in re.findall(r'\((\d+),\s*(\d+)\)',l[i+1])]
        turns=[x.split(' | ') for x in l[i+2:i+2+n]]
        docs.append((n,doc,pairs,[labels[x[2]] for x in turns],[x[1] for x in turns]));i+=n+2
    docs=sorted(docs,reverse=True)[:4];N=max(x[0] for x in docs);B=len(docs)
    torch.set_num_threads(1);torch.manual_seed(0xC0DE);dev=torch.device(a.device)
    valid=torch.arange(N,device=dev)[None,:]<torch.tensor([x[0] for x in docs],device=dev)[:,None]
    legal=(valid[:,:,None]&valid[:,None,:]).tril();g=torch.zeros(B,N,N,dtype=torch.long,device=dev)
    lab=torch.zeros(B,N,dtype=torch.long,device=dev);clab=lab.clone();sp=lab.clone()
    for b,(n,doc,pairs,y,speakers) in enumerate(docs):
        lab[b,:n]=torch.tensor(y,device=dev);ss={x:j for j,x in enumerate(dict.fromkeys(speakers))}
        sp[b,:n]=torch.tensor([ss[x] for x in speakers],device=dev)
        for e,c in pairs:g[b,e,c]=1;clab[b,c]=1
    rnd=lambda *shape:torch.randn(*shape,device=dev)
    bundle=dict(h=rnd(B,N,1536),pre=rnd(B,N,1536),views=rnd(B,4,N,1536),states=rnd(B,4,N,192),
                shared_state=rnd(B,N,192),a=rnd(B,N,N).tanh(),bret=rnd(B,N,N).tanh(),
                b=rnd(B,N,N,2),r=rnd(B,N,N,2),emo=rnd(B,N,7),cause=rnd(B,N,2),valid=valid,legal=legal,speakers=sp)
    results={}
    for name in ('edit','edit_count_remote','edit_recover','edit_reject','edit_rank','edit_wide'):
        m=QuerySetVerifier(1536,192,PRESETS[name]).to(dev)
        out=m(bundle);loss,_=m.objective(out,g);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        with torch.no_grad():
            m.edit[-1].bias.fill_(4);o=m(bundle)
            assert not (o['scope']&~legal).any()
            if name=='edit_recover':assert (o['delta']>=0).all()
            if name=='edit_reject':assert (o['delta']<=0).all()
            raw=bundle['b']+bundle['r'];f=project_margin(raw,o['delta'],o['scope'])
            assert torch.equal(f[~o['scope']],raw[~o['scope']])
        results[name]=sum(p.numel() for p in m.parameters())
    parent=QuerySetVerifier(1536,192,PRESETS['edit_count_remote']).to(dev).eval()
    with torch.no_grad():o=parent(bundle)
    m=EndpointFeedback(1536,192,96,PRESETS['endpoint_count_remote']).to(dev)
    e,c=m(bundle,o);l=m.objective(e,c,lab,clab,valid);l.backward()
    assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    results['endpoint_both_new']=sum(p.numel() for p in m.parameters())
    print('REAL SHAPE PASS',B,N,'legal',int(legal.sum()),'gold',int((legal&g.bool()).sum()),'parameters',results)
if __name__=='__main__':main()
