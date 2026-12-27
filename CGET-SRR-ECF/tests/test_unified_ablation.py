"""Full synthetic cohort: actual code and checkpoint/selection protocol, toy BERT/data."""
import sys,subprocess,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ablation_fixture import install,config,batch,Tok
install()
import torch
torch.set_num_threads(1)
import run_ablation as r
from src.coupled_evidence import CoupledEvidence
from src.cetl_evidence import TargetEvidence
from src.qpsv_model import QPSV

def fixture_data(p,seed,allow_test=False):
    if allow_test:
        assert (Path(p["ablation_run_dir"])/"TEST_LOCK.json").is_file()
    b=batch()
    return config(r.Cfg),Tok(),[b],[b],[b] if allow_test else None

def test_math():
    torch.manual_seed(3)
    old=TargetEvidence(16,8,12,True)
    new=CoupledEvidence(16,8,12,"token");new.load_state_dict(old.state_dict(),strict=True)
    for b in (old,new):
        b.target.out.weight.data.fill_(.1);b.source.out.weight.data.fill_(.1)
    # Keep biases and all remaining parameters exactly matched.
    new.load_state_dict(old.state_dict(),strict=True)
    h=torch.randn(2,3,16);t=torch.randn(2,3,4,8)
    valid=torch.tensor([[True,True,True],[True,True,False]])
    legal=valid[:,:,None]&valid[:,None,:]&torch.ones(3,3,dtype=torch.bool).tril()
    tm=valid[...,None].expand(-1,-1,4).clone();tm[0,1,2:]=False
    _,ht,hs,_=old(h,t,tm,legal,valid)
    a,b,v,p,mask,conf=new(h,h,t,tm,legal,valid)
    torch.testing.assert_close(a,ht);torch.testing.assert_close(b,hs)
    assert not v[~legal].any()
    shifted=new(h,h+.8*torch.randn_like(h),t,tm,legal,valid)[2]
    assert not torch.allclose(v,shifted)
    coarse=CoupledEvidence(16,8,12,"utterance");coarse.load_state_dict(new.state_dict())
    a,b,v,p,mask,conf=coarse(h,h,t,tm,legal,valid)
    assert p.shape[-1]==1 and v.shape==(2,3,3,12)
    changed=t.clone();changed[~tm]=1e5
    torch.testing.assert_close(v,coarse(h,h,changed,tm,legal,valid)[2])
    assert sum(x.numel() for x in coarse.parameters())==sum(x.numel() for x in new.parameters())
    print("SYNTHETIC EVIDENCE MATH PASS")

def main():
    test_math()
    with tempfile.TemporaryDirectory(prefix="ecf_ablation_fixture_") as td:
        d=Path(td)
        p=dict(protocol_version="ecf-coupled-ablation-v2",run="fixture",ablation_run_dir=str(d),
           seeds=[7],seed=7,epochs=2,head_epochs=2,batch_size=2,dim=12,source_seed=0xC0DE,
           source_steps=2,source_batch_size=2,source_class_weights=[1.]*7,
           imported_sources=[],new_sources=list(r.ARMS),rows=r.read(r.ROOT/"ablation_matrix.json"),
           mother_preset="q_nt_cos",head_preset="edit",plan_id="SYNTHETIC_NOT_ECF")
        r.save(d/"PLAN.json",p)
        subprocess.run([sys.executable,str(r.ROOT/"source_pretrain/tests/test_ablation_source_pair.py"),str(d/"PLAN.json")],check=True)
        r.setup_data=fixture_data
        # Verify selective transfer before any target model is trained.
        c,tok,*_=fixture_data(p,7)
        fresh,_=r.build_mother(p,"M7",7,c,tok)
        fresh_state={k:v.detach().clone() for k,v in fresh.state_dict().items()}
        trans=r.apply_source(p,"M7",fresh)
        assert trans["arm"]=="decoupled_soft" and trans["mode"]=="encoder"
        assert not any(k.startswith("evidence.") for k in trans["loaded_keys"])
        complete,_=r.build_mother(p,"M0",7,c,tok)
        tr0=r.apply_source(p,"M0",complete)
        assert trans["source_sha256"]==tr0["source_sha256"]
        assert set(tr0["loaded_keys"])-set(trans["loaded_keys"])=={k for k in fresh_state if k.startswith("evidence.")}
        for k,v in fresh.state_dict().items():
            if k in trans["loaded_keys"]:torch.testing.assert_close(v,complete.state_dict()[k],rtol=0,atol=0)
            else:torch.testing.assert_close(v,fresh_state[k],rtol=0,atol=0)
        assert any(not torch.equal(complete.state_dict()[k],v) for k,v in fresh_state.items() if k.startswith("evidence."))
        print("SYNTHETIC SELECTIVE TRANSFER PASS")
        try:r.seal(p)
        except (FileNotFoundError,RuntimeError):pass
        else:raise AssertionError("Test seal allowed before complete cohort")
        # Test access must fail prior to the lock.
        try:r.test_job(p,"D0",7)
        except (FileNotFoundError,RuntimeError):pass
        else:raise AssertionError("Early Test allowed")
        for m in r.MOTHERS:
            r.train_mother(p,m,7);r.replay(p,"mothers",m,7)
        # Check actual M0 mother exports, live span evidence and Gold invariance.
        c,tok,tr,va,te=fixture_data(p,7)
        mother,c,mr=r.load_mother(p,"M0",7,c,tok);mother.eval()
        b=batch();changed=dict(b,labels=torch.tensor([[2,1,3],[4,6,-100]]),
             cause_labels=1-b["cause_labels"],pairs=b["pairs"].flip(-1))
        with torch.no_grad():
            _,a=mother(**b);v=mother.proposal["pair_evidence"].clone()
            _,aa=mother(**changed)
            for x,y in zip(a,aa):torch.testing.assert_close(x,y,rtol=0,atol=0)
            torch.testing.assert_close(v,mother.proposal["pair_evidence"],rtol=0,atol=0)
        for m in r.HEADS:
            r.train_head(p,m,7);r.replay(p,"jobs",m,7)
        r.collect(p,"valid")
        assert not list(d.rglob("test_result.json"))
        r.seal(p)
        for m in r.ROWS:r.test_job(p,m,7)
        r.collect(p,"test")
        assert len(list(d.rglob("TEST_COMPLETE.json")))==14
        import csv
        with open(d/"test_paper_table.csv",encoding="utf-8-sig") as f:
            main=list(csv.DictReader(f))
        with open(d/"test_role_table.csv",encoding="utf-8-sig") as f:
            roles=list(csv.DictReader(f))
        with open(d/"test_results_by_seed.csv",encoding="utf-8-sig") as f:
            all_rows=list(csv.DictReader(f))
        assert [x["Methods"] for x in main]==[r.row(p,k)["name"] for k in r.MAIN_ROWS]
        assert [x["Methods"] for x in roles]==[r.row(p,k)["name"] for k in r.ROLE_ROWS]
        assert len(main)==10 and len(roles)==5 and len(all_rows)==14
        assert main[0]["Pair_F1"]==roles[0]["Pair_F1"]
        assert not list(d.glob("*_analysis.zip"))  # No automatic private-data archive
        a=r.read(d/"jobs/s7/M0/test_result.json")
        assert a["token_evidence_examples"]
        print("SYNTHETIC COHORT PASS: 3 source arms, 12 mothers, 13 heads, 14 reports; no real ECF result.")
if __name__=="__main__":main()
