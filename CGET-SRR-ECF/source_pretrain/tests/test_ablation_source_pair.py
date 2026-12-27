"""Use real CETL-v2 source trainer/diagnostics with synthetic encoder/data only."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.append(str(ROOT.parent/"tests"))
from ablation_fixture import install,config,batch,Tok
install()
import torch
torch.set_num_threads(1)
import source_train as st
from run_experiment import Cfg,seed,optimizer
from src.network import HiLoCETL
from src.presets import SOURCES
from train_ablation_source import finalize_source

def tiny_setup(p,name,allow_cpu):
    c=config(Cfg);c.modality="text";c.seed=p["source_seed"]
    b=batch();B,N=b["labels"].shape
    valid=torch.arange(N)[None]<b["utterance_nums"][:,None]
    b.update(source_known=valid.clone(),source_cause_known=valid.clone(),
             span_gold=torch.zeros(B,N,N,3,dtype=torch.bool),
             span_lost=torch.zeros(B,N,N,dtype=torch.bool),group_data=[([],[]) for _ in range(B)])
    b["span_gold"][0,1,0,1]=True
    b["span_gold"][0,2,1,0]=True
    b["span_gold"][1,1,0,0]=True
    seed(c.seed)
    model=HiLoCETL(c,Tok(),"hilo_stable",p["dim"],source=SOURCES[name])
    opt=optimizer(model,c);seed(c.seed)
    return model,None,opt,Tok(),[b],[b],c
def main():
    p=json.loads(Path(sys.argv[1]).read_text());st.setup_source=tiny_setup
    # Decoupling changes only the explicit scoring head. All common weights
    # start identically, and each arm resets the training RNG after creation.
    initial=[]
    for arm in p["new_sources"]:
        m,*_=tiny_setup(p,arm,True)
        initial.append({k:v.detach().clone() for k,v in m.state_dict().items()
                        if not k.startswith("span_head.")})
        assert (m.span_head is None)==(arm=="shared_soft")
    for s in initial[1:]:
        assert s.keys()==initial[0].keys()
        assert all(torch.equal(s[k],v) for k,v in initial[0].items())
    for arm in p["new_sources"]:
        st.run(p,arm,allow_cpu=True,smoke=False);finalize_source(p,arm)
    a=st.torch.load(Path(p["ablation_run_dir"])/"pretrain/decoupled_soft/source.pt",map_location="cpu")["state"]
    b=st.torch.load(Path(p["ablation_run_dir"])/"pretrain/decoupled_pair_only/source.pt",map_location="cpu")["state"]
    c=st.torch.load(Path(p["ablation_run_dir"])/"pretrain/shared_soft/source.pt",map_location="cpu")["state"]
    assert set(a)==set(b)==set(c)
    assert any(not torch.equal(a[k],b[k]) for k in a if k.startswith(("bert.","fusion.")))
    assert any(not torch.equal(a[k],c[k]) for k in a if k.startswith("evidence.query."))
    assert not any(k.startswith("span_head.") for k in a)
    print("SYNTHETIC SOURCE THREE-ARM PASS")
if __name__=="__main__":main()
