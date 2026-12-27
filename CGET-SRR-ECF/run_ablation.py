"""Complete ECF ablation runner. Only this entry is used for new paper runs."""
import argparse,collections,csv,datetime,fcntl,json,os,random,statistics,subprocess,sys,time,zipfile
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml
from transformers import AutoTokenizer
from ablation_protocol import *
from run_qdcm import Cfg
from presets import get
from qpsv_presets import PRESETS
from src.loader import read_data,read_video,build_dict,build_speaker_dict,SupervisedDataset,CollateFN
from src.proposal_model import ProposalHiLo
from src.qpsv_model import QPSV
from src.qpsv_audit import FusionAudit,cache_batches,move
from src.metrics import score_pairs
from src.tools import set_seed

def seed_all(s):
    set_seed(s)
    if hasattr(torch.backends.cuda.matmul,"allow_tf32"):torch.backends.cuda.matmul.allow_tf32=False
    if hasattr(torch.backends.cudnn,"allow_tf32"):torch.backends.cudnn.allow_tf32=False

def setup_data(p,seed,allow_test=False):
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for official ECF runs")
    c=Cfg(yaml.safe_load((ROOT/"src/config.yaml").read_text()))
    c.update(model_name="bert",modality="all",padding_mode="corrected",
             device=torch.device("cuda:0"),seed=seed,bert_path=p["bert_dir"],
             dataset_dir=p["data_dir"],batch_size=p["batch_size"],epoch_size=p["epochs"],
             target_dir=p["ablation_run_dir"],save_name="unused.pt")
    # Same historical transductive speaker dictionary, but no Test iterator
    # is constructed before the locked Test phase.
    ds={s:read_data(str(Path(p["data_dir"])/(s+".txt"))) for s in ("train","valid","test")}
    c.label_dict=build_dict(ds["train"])
    c.speaker_dict=build_speaker_dict(ds["train"]+ds["valid"]+ds["test"])
    if c.label_dict!=LABELS:raise RuntimeError("Official ECF label identity mismatch")
    ds.update(label_dict=c.label_dict,speaker_dict=c.speaker_dict)
    tok=AutoTokenizer.from_pretrained(c.bert_path,padding_side="right",use_fast=False,local_files_only=True)
    coll=CollateFN(tokenizer=tok,config=c,video_map=read_video(True,c.dataset_dir),audio_map=read_video(False,c.dataset_dir))
    def loader(split):
        return DataLoader(SupervisedDataset(ds,split),batch_size=c.batch_size,
             collate_fn=coll,shuffle=split=="train",num_workers=0,
             generator=torch.Generator().manual_seed(seed) if split=="train" else None)
    return c,tok,loader("train"),loader("valid"),loader("test") if allow_test else None

def mother_cfg(c,p,m):
    r=row(p,m)
    c=Cfg(c);c.update(get(p["mother_preset"]))
    c.update(role_mode=r["role_mode"],unified_evidence=True,evidence_dim=p["dim"],
             evidence_granularity=r["evidence_granularity"],evidence_coupling=r["coupling"])
    return c

def build_mother(p,m,seed,c,tok):
    seed_all(seed)
    c=mother_cfg(c,p,m)
    return ProposalHiLo(c,tok).to(c.device),c

def apply_source(p,m,model):
    arm=source_arm(p,m)
    mode=row(p,m)["transfer_mode"]
    prefixes=transfer_prefixes(p,m)
    if arm is None:
        if mode!="none":raise RuntimeError("No-source arm cannot transfer weights")
        return {"arm":None,"mode":mode,"loaded_keys":[],"source_sha256":None}
    rec=source_receipt(p,arm)
    ck=load_ck(Path(p["ablation_run_dir"])/"pretrain"/arm/"source.pt")
    if (ck["plan_id"],ck["source"],ck["steps"],ck["source_seed"])!=(p["plan_id"],arm,p["source_steps"],p["source_seed"]):
        raise RuntimeError("Incorrect source payload")
    target=model.state_dict();src=ck["state"]
    all_expected={k for k in target if k.startswith(TRANSFER_PREFIXES)}
    available={k for k in src if k.startswith(TRANSFER_PREFIXES)}
    if all_expected!=available:
        raise RuntimeError("Transfer key mismatch: missing="+str(sorted(all_expected-available))+" extra="+str(sorted(available-all_expected)))
    expected={k for k in all_expected if k.startswith(prefixes)}
    if not expected or (any(k.startswith("evidence.") for k in expected)!=(mode=="full")):
        raise RuntimeError("Incorrect encoder/evidence transfer scope")
    fresh={k:v.detach().clone() for k,v in target.items()
           if k.startswith("evidence.") and mode=="encoder"}
    for k in sorted(expected):
        if target[k].shape!=src[k].shape or target[k].dtype!=src[k].dtype:
            raise RuntimeError("Transfer tensor mismatch: "+k)
        target[k]=src[k]
    model.load_state_dict(target,strict=True)
    for k,v in fresh.items():
        if not torch.equal(model.state_dict()[k],v):
            raise RuntimeError("Fresh implicit evidence parameter was overwritten: "+k)
    return {"arm":arm,"mode":mode,"loaded_keys":sorted(expected),"source_sha256":rec["checkpoint_sha256"]}

def make_spec(p,m):
    r=row(p,m)
    return replace(PRESETS[p["head_preset"]],remote=0,count=False,rank=0.,
                   strict_pairwise=not r["set_interaction"],
                   pair_evidence_dim=p["dim"],shared_pair_evidence=not r["coupling"])

class InitialView(nn.Module):
    """Expose initial proposals to the same evaluator without freezing training weights."""
    def __init__(self,mother):
        super().__init__();self.mother=mother;self.last_raw=None;self.last_info=None
        self.last_stats={};self.verifier=None
    def forward(self,**data):
        loss,out=self.mother(**data)
        self.last_raw=tuple(x.detach() for x in out)
        self.last_stats=self.mother.last_stats
        return loss,out

class DetailedAudit(FusionAudit):
    """Retain the original ECF evaluator; add full-Gold set and evidence diagnostics."""
    def re_init(self):
        super().re_init();self.evidence_records=[]
    def add_output(self,data,out):
        super().add_output(data,out)
        ev=getattr(self.model.mother,"last_evidence",None)
        if ev is None:return
        # Save real token scores for the first 10 test dialogues in loader order.
        # Selection is deterministic, not based on whether our prediction is correct.
        for i,doc in enumerate(data["doc_ids"]):
            if len(self.evidence_records)>=10:break
            n=int(data["utterance_nums"][i])
            ids=data["input_ids"];parts=data["indices"][i]
            toks=[self.model.mother.tokenizer.convert_ids_to_tokens(ids[k,a:z].detach().cpu().tolist()) for k,a,z in parts]
            scores=ev["scores"][i,:n,:n].cpu()
            tm=ev["mask"][i,:n].cpu()
            legal=out[3][i,:n,:n].bool().cpu()
            gold={tuple(x) for x in data["pairs"][i,:int(data["pair_nums"][i])].cpu().tolist()}
            rec=[]
            for e,c in legal.nonzero().tolist():
                rec.append(dict(emotion=e,cause=c,gold=(e,c) in gold,
                                scores=scores[e,c][tm[c]].tolist(),
                                confidence=float(ev["confidence"][i,e,c].detach().cpu())))
            self.evidence_records.append(dict(doc=int(doc),tokens=toks,pairs=rec,
                granularity=self.model.mother.evidence.granularity,
                score_definition="sigmoid token/utterance relevance; not normalized attention"))
    def evaluate(self,loader,split,details=False):
        mother=self.model.mother
        mother.collect_evidence=bool(details and split=="test")
        try:r=super().evaluate(loader,split,details=True)
        finally:mother.collect_evidence=False
        # Original FusionAudit counts legal rows; here compute exact sets against
        # the full Gold denominator including future-cause relations.
        gr={k:{t:{"p":set(),"g":set(),"rows":0,"exact":0} for t in ("raw","final")}
            for k in ("0","1","2","3+","all","positive")}
        for d in r["dialogues"]:
            gold={tuple(x) for x in d["gold"]}
            n=len(d["gold_emo"])
            for i in range(n):
                g={j for a,j in gold if a==i};k=str(len(g)) if len(g)<3 else "3+"
                for tag in ("raw","final"):
                    pred={j for a,j in d[tag] if a==i}
                    for bucket in (k,"all")+(("positive",) if g else ()):
                        v=gr[bucket][tag];v["rows"]+=1;v["exact"]+=int(pred==g)
                        v["p"].update((d["doc"],i,j) for j in pred)
                        v["g"].update((d["doc"],i,j) for j in g)
        r["full_gold_cause_sets"]={}
        for k,z in gr.items():
            r["full_gold_cause_sets"][k]={t:dict(score_pairs(v["p"],v["g"]),
                 rows=v["rows"],exact_count=v["exact"],exact_match=100*v["exact"]/max(1,v["rows"])) for t,v in z.items()}
        if details:
            if self.evidence_records:r["token_evidence_examples"]=self.evidence_records
        else:r.pop("dialogues",None)
        return r

def audit(model,c,tr,va,te):
    return DetailedAudit(model,c,tr,va,te)

def optimizer_mother(model,c):
    # Same fixed lr groups as the actual NT2 training; weight decay is 0.
    b=list(model.bert.parameters());bp=set(b)
    return torch.optim.AdamW([{"params":b,"lr":float(c.bert_lr)},
       {"params":[x for x in model.parameters() if x not in bp],"lr":float(c.learning_rate)}],
       eps=float(c.adam_epsilon),weight_decay=float(c.weight_decay))

def cpu_state(state):
    return {k:v.detach().cpu() for k,v in state.items()}

def check_report(a,b):
    if a["prediction_sha256"]!=b["prediction_sha256"]:raise RuntimeError("Validation predictions changed on replay")
    for group in ("table2","table4"):
        if group=="table2":
            for k in a[group]:
                for v in ("P","R","F1"):
                    if abs(float(a[group][k][v])-float(b[group][k][v]))>1e-7:raise RuntimeError("Validation metric changed")
        else:
            for k in a[group]:
                if abs(float(a[group][k])-float(b[group][k]))>1e-7:raise RuntimeError("Typed metric changed")

def settings(p,kind,m,seed,parent_hash=None,source_hash=None):
    return dict(plan_id=p["plan_id"],kind=kind,row=m,seed=seed,row_config=row(p,m),
                mother_sha256=parent_hash,source_sha256=source_hash,
                epochs=p["epochs"] if kind=="mothers" else p["head_epochs"],
                mother_preset=p["mother_preset"],head_spec=None if kind=="mothers" else asdict(make_spec(p,m)))

def select_report(report):
    return float(report["table2"]["Pair"]["F1"])

def train_loop(p,d,kind,m,seed,model,c,tr,va,te,conf,opt,cached=False):
    if d.exists():raise RuntimeError("Output directory exists; recover or reuse verified completion: "+str(d))
    d.mkdir(parents=True);save(d/"config.json",conf)
    hist=[];best=-float("inf");start=time.monotonic()
    a=audit(model if kind=="jobs" else InitialView(model),c,tr,va,te)
    if cached:
        tc=cache_batches(model,tr);vc=cache_batches(model,va)
    else:tc=vc=None
    params=[x for x in model.parameters() if x.requires_grad]
    # Reset the training RNG after constructing or loading each model.
    seed_all(seed)
    for ep in range(conf["epochs"]):
        model.train();model.global_epoch=ep
        if cached:
            order=list(range(len(tc)));random.Random(seed+ep).shuffle(order);iterator=(tc[i] for i in order)
        else:iterator=iter(tr)
        losses=[];stats=collections.defaultdict(list)
        for item in iterator:
            opt.zero_grad(set_to_none=True)
            if cached:
                q,b=item;loss,_=model.forward_bundle(move(q,c.device),move(b,c.device))
            else:loss,_=model(**item)
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,float(c.max_grad_norm),error_if_nonfinite=True)
            if kind=="jobs" and any(x.grad is not None for x in model.mother.parameters()):
                raise RuntimeError("Frozen mother gradient leak")
            opt.step();losses.append(float(loss.detach()))
            for k,v in model.last_stats.items():
                if isinstance(v,(int,float)):stats[k].append(v)
        if not losses:raise RuntimeError("Empty training loader")
        report=a.evaluate(vc if cached else va,"valid")
        report["checkpoint_epoch"]=ep+1
        if kind=="jobs":
            mr=read(job(p,"mothers",row(p,m)["mother"],seed)/"best_valid.json")
            if report["raw_prediction_sha256"]!=mr["prediction_sha256"]:
                raise RuntimeError("Frozen mother's initial Valid predictions changed")
        sc=select_report(report)
        if sc>best:
            best=sc
            state=model.state_dict() if kind=="mothers" else model.small_state()
            checkpoint(d/"best.pt",dict(settings=conf,epoch=ep+1,score=sc,state=cpu_state(state)))
            save(d/"best_valid.json",report)
        hist.append(dict(epoch=ep+1,train_loss=sum(losses)/len(losses),
                   selection_score=sc,valid=report,
                   train_diagnostics={k:sum(v)/len(v) for k,v in stats.items()}))
        save(d/"history.json",hist)
        print(kind,m,"seed",seed,"epoch",ep+1,"Valid Pair",round(sc,4),
              "Emotion",round(report["table2"]["Emotion"]["F1"],4),
              "Cause",round(report["table2"]["Cause"]["F1"],4),flush=True)
    ck=load_ck(d/"best.pt")
    if kind=="mothers":model.load_state_dict(ck["state"],strict=True)
    else:model.load_small(ck["state"])
    model.global_epoch=ck["epoch"]-1
    # Live replay (not from cached features) immediately after selection.
    result=a.evaluate(va,"valid",details=True);result["checkpoint_epoch"]=ck["epoch"]
    expected=read(d/"best_valid.json");check_report(expected,result)
    save(d/"replay_in_process.json",result)
    save(d/"COMPLETE.json",dict(plan_id=p["plan_id"],kind=kind,row=m,seed=seed,
        epoch=ck["epoch"],score=ck["score"],checkpoint_sha256=sha(d/"best.pt"),
        valid_sha256=sha(d/"best_valid.json"),history_sha256=sha(d/"history.json"),
        prediction_sha256=result["prediction_sha256"],mother_sha256=conf["mother_sha256"],
        source_sha256=conf["source_sha256"],passed=True,elapsed_seconds=time.monotonic()-start,
        parameters=sum(x.numel() for x in model.parameters()),trainable_parameters=sum(x.numel() for x in params)))

def train_mother(p,m,seed):
    d=job(p,"mothers",m,seed)
    if (d/"COMPLETE.json").exists():
        receipt(p,d,"mothers",m,seed);return
    if d.exists():raise RuntimeError("Incomplete mother; recover it first: "+str(d))
    c,tok,tr,va,te=setup_data(p,seed)
    mother,c=build_mother(p,m,seed,c,tok)
    trans=apply_source(p,m,mother)
    conf=settings(p,"mothers",m,seed,source_hash=trans["source_sha256"])
    # Keep transfer identity within checkpoint settings and receipt chain.
    conf["transfer"]=trans
    train_loop(p,d,"mothers",m,seed,mother,c,tr,va,te,conf,optimizer_mother(mother,c))

def load_mother(p,m,seed,c,tok):
    d=job(p,"mothers",m,seed);r=receipt(p,d,"mothers",m,seed)
    if r["source_sha256"]!=expected_source(p,m):raise RuntimeError("Mother source changed")
    mother,c=build_mother(p,m,seed,c,tok)
    ck=load_ck(d/"best.pt")
    expected=settings(p,"mothers",m,seed,source_hash=r["source_sha256"])
    actual=dict(ck["settings"]);trans=actual.pop("transfer")
    expected_keys=sorted(k for k in mother.state_dict() if k.startswith(transfer_prefixes(p,m)))
    if (actual!=expected or trans["source_sha256"]!=r["source_sha256"] or ck["epoch"]!=r["epoch"]
        or trans["mode"]!=row(p,m)["transfer_mode"] or trans["arm"]!=source_arm(p,m)
        or trans["loaded_keys"]!=expected_keys):
        raise RuntimeError("Mother settings or transfer scope changed")
    mother.load_state_dict(ck["state"],strict=True);mother.global_epoch=ck["epoch"]-1
    return mother,c,r

def train_head(p,m,seed):
    d=job(p,"jobs",m,seed)
    if (d/"COMPLETE.json").exists():
        receipt(p,d,"jobs",m,seed);return
    if d.exists():raise RuntimeError("Incomplete head; recover it first: "+str(d))
    c,tok,tr,va,te=setup_data(p,seed)
    mother,c,r=load_mother(p,row(p,m)["mother"],seed,c,tok)
    seed_all(seed);spec=make_spec(p,m);model=QPSV(mother,spec).to(c.device)
    conf=settings(p,"jobs",m,seed,parent_hash=r["checkpoint_sha256"])
    opt=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=spec.lr,
                         eps=float(c.adam_epsilon),weight_decay=0.)
    train_loop(p,d,"jobs",m,seed,model,c,tr,va,te,conf,opt,cached=True)

def load_model(p,kind,m,seed,allow_test=False):
    c,tok,tr,va,te=setup_data(p,seed,allow_test)
    mid=m if kind=="mothers" else row(p,m)["mother"]
    mother,c,mr=load_mother(p,mid,seed,c,tok)
    if kind=="mothers" or m=="D0":
        return InitialView(mother),c,tr,va,te,mr
    d=job(p,"jobs",m,seed);r=receipt(p,d,"jobs",m,seed)
    conf=settings(p,"jobs",m,seed,parent_hash=mr["checkpoint_sha256"])
    ck=load_ck(d/"best.pt")
    if ck["settings"]!=conf or ck["epoch"]!=r["epoch"] or ck["score"]!=r["score"]:
        raise RuntimeError("Head checkpoint/settings mismatch")
    seed_all(seed);model=QPSV(mother,make_spec(p,m)).to(c.device)
    model.load_small(ck["state"]);model.global_epoch=ck["epoch"]-1
    return model,c,tr,va,te,r

def replay(p,kind,m,seed):
    d=job(p,kind,m,seed);r=receipt(p,d,kind,m,seed)
    hist=read(d/"history.json")
    count=p["epochs"] if kind=="mothers" else p["head_epochs"]
    if [x["epoch"] for x in hist]!=list(range(1,count+1)):raise RuntimeError("Incomplete epochs")
    best=max(hist,key=lambda x:x["selection_score"])
    if best["epoch"]!=r["epoch"] or best["selection_score"]!=r["score"]:raise RuntimeError("Not Valid maximum")
    model,c,tr,va,te,_=load_model(p,kind,m,seed)
    a=audit(model,c,tr,va,te)
    result=a.evaluate(va,"valid",details=True);again=a.evaluate(va,"valid")
    check_report(read(d/"best_valid.json"),result);check_report(result,again)
    result["checkpoint_epoch"]=r["epoch"]
    if kind=="jobs":
        parent=read(job(p,"mothers",row(p,m)["mother"],seed)/"best_valid.json")
        if result["raw_prediction_sha256"]!=parent["prediction_sha256"]:raise RuntimeError("Raw Valid mismatch")
    save(d/"replay_valid.json",result)
    save(d/"REPLAY_COMPLETE.json",dict(passed=True,epoch=r["epoch"],checkpoint_sha256=r["checkpoint_sha256"],
         prediction_sha256=result["prediction_sha256"],replay_report_sha256=sha(d/"replay_valid.json")))
    print("REPLAY PASS",kind,m,seed,flush=True)

def test_job(p,m,seed):
    d=job(p,"jobs",m,seed);rd=Path(p["ablation_run_dir"])
    # Master has verified the full cohort; recheck this job and its parent
    # against the immutable lock before any Test iterator is constructed.
    lock=read(rd/"TEST_LOCK.json")
    if lock["plan_id"]!=p["plan_id"]:raise RuntimeError("Wrong Test lock")
    mid=row(p,m)["mother"];md=job(p,"mothers",mid,seed)
    mr=receipt(p,md,"mothers",mid,seed)
    if lock["jobs"][f"mothers/s{seed}/{mid}"]!=mr:raise RuntimeError("Locked mother changed")
    if m=="D0":r=mr
    else:
        r=receipt(p,d,"jobs",m,seed)
        if lock["jobs"][f"jobs/s{seed}/{m}"]!=r:raise RuntimeError("Locked head changed")
    if (d/"TEST_COMPLETE.json").exists():
        t=read(d/"TEST_COMPLETE.json")
        if t["checkpoint_sha256"]!=r["checkpoint_sha256"] or t["report_sha256"]!=sha(d/"test_result.json") or t["plan_id"]!=p["plan_id"]:
            raise RuntimeError("Existing Test artifact changed")
        return
    if (d/"test_result.json").exists():raise RuntimeError("Incomplete Test receipt; preserve the run")
    model,c,tr,va,te,_=load_model(p,"jobs",m,seed,allow_test=True)
    a=audit(model,c,tr,va,te);valid=a.evaluate(va,"valid")
    expected=read((md if m=="D0" else d)/"best_valid.json")
    check_report(expected,valid)
    result=a.evaluate(te,"test",details=True);result["checkpoint_epoch"]=r["epoch"]
    d.mkdir(parents=True,exist_ok=True);save(d/"test_result.json",result)
    save(d/"TEST_COMPLETE.json",dict(plan_id=p["plan_id"],passed=True,epoch=r["epoch"],
        checkpoint_sha256=r["checkpoint_sha256"],mother_sha256=mr["checkpoint_sha256"],
        prediction_sha256=result["prediction_sha256"],report_sha256=sha(d/"test_result.json")))
    print("TEST PASS",m,seed,round(select_report(result),4),flush=True)

def csvout(path,records):
    if not records:return
    with open(path,"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def collect(p,split):
    rd=Path(p["ablation_run_dir"]);rows=[];set_rows=[];action_rows=[]
    for seed in p["seeds"]:
        for m in ROWS:
            d=job(p,"jobs",m,seed)
            if split=="valid":
                md=job(p,"mothers","M0",seed)
                path=(md if m=="D0" else d)/"best_valid.json"
            else:
                t=read(d/"TEST_COMPLETE.json");path=d/"test_result.json"
                if t["report_sha256"]!=sha(path) or t["plan_id"]!=p["plan_id"]:raise RuntimeError("Test receipt mismatch")
            r=read(path)
            x=dict(dataset="ECF",modality="All",seed=seed,id=m,method=row(p,m)["name"],split=split,epoch=r["checkpoint_epoch"])
            x.update({f"{k}_{v}":r["table2"][k][v] for k in ("Emotion","Cause","Pair") for v in ("P","R","F1")})
            x.update({f"Typed_{k}":v for k,v in r["table4"].items()})
            x.update({f"Pair_{k}":r["table2"]["Pair"][k] for k in ("TP","Pred","Gold")})
            x["Initial_Pair_F1"]=r["raw_same_model"]["F1"]
            x["Prediction_SHA256"]=r["prediction_sha256"];rows.append(x)
            for k,z in r["full_gold_cause_sets"].items():
                for tag,v in z.items():set_rows.append(dict(seed=seed,id=m,cause_count=k,stage=tag,**v))
            action_rows.append(dict(seed=seed,id=m,**r["raw_to_final_changes"]))
        # M0/M5/D0 share exactly one initial mother.
        subset={r["id"]:r for r in rows if r["seed"]==seed}
        for r in subset.values():r["Delta_F1_vs_Full"]=r["Pair_F1"]-subset["M0"]["Pair_F1"]
        if split=="test":
            m0=read(job(p,"jobs","M0",seed)/"test_result.json")
            m5=read(job(p,"jobs","M5",seed)/"test_result.json")
            d0=read(job(p,"jobs","D0",seed)/"test_result.json")
            if not m0["raw_prediction_sha256"]==m5["raw_prediction_sha256"]==d0["prediction_sha256"]:
                raise RuntimeError("M0/M5/D0 Test initial proposals differ")
    csvout(rd/(split+"_results_by_seed.csv"),rows)
    csvout(rd/(split+"_cause_sets.csv"),set_rows)
    csvout(rd/(split+"_relation_changes.csv"),action_rows)
    metrics=[k for k in rows[0] if k.startswith(("Emotion_","Cause_","Pair_","Typed_")) or k in ("Initial_Pair_F1","Delta_F1_vs_Full")]
    summary=[]
    for m in ROWS:
        group=[x for x in rows if x["id"]==m]
        x=dict(id=m,method=row(p,m)["name"],seeds=len(group))
        for k in metrics:
            a=[float(g[k]) for g in group];x[k+"_mean"]=statistics.mean(a)
            x[k+"_std"]=statistics.stdev(a) if len(a)>1 else ""
        summary.append(x)
    csvout(rd/(split+"_summary.csv"),summary)
    csvout(rd/(split+"_paper_table.csv"),
        [dict(Methods=x["method"],Pair_P=x["Pair_P_mean"],Pair_R=x["Pair_R_mean"],Pair_F1=x["Pair_F1_mean"],
              Pair_F1_SD=x["Pair_F1_std"],Delta_F1=x["Delta_F1_vs_Full_mean"],Seeds=x["seeds"])
         for x in summary if x["id"] in MAIN_ROWS])
    csvout(rd/(split+"_role_table.csv"),
        [dict(Methods=x["method"],**{f"{k}_{v}":x[f"{k}_{v}_mean"]
               for k in ("Emotion","Cause","Pair") for v in ("P","R","F1")},
              Pair_F1_SD=x["Pair_F1_std"],Seeds=x["seeds"])
         for rid in ROLE_ROWS for x in summary if x["id"]==rid])
    grad_rows=[]
    for arm in ARMS:
        source_receipt(p,arm)
        audit=read(rd/"pretrain"/arm/"SPAN_TRANSFER_AUDIT.json")
        for name,values in audit["gradient_alignment"].items():
            grad_rows.append(dict(source=arm,parameter_or_activation=name,**values))
    csvout(rd/"source_gradient_analysis.csv",grad_rows)
    print("COLLECTED",split,len(rows),"rows",flush=True)
    if split=="test":
        print("TEST RESULTS SAVED LOCALLY; do not publish the run directory.",flush=True)

def smoke_target(p):
    c,tok,tr,va,_=setup_data(p,p["seeds"][0])
    data=next(iter(tr));seed=p["seeds"][0]
    for m in ("M0","M1","M2","M6","R1","R2","R3","R4"):
        mother,mc=build_mother(p,m,seed,c,tok)
        mother.train();mother.global_epoch=5
        loss,out=mother(**data);loss.backward()
        torch.nn.utils.clip_grad_norm_(mother.parameters(),float(mc.max_grad_norm),error_if_nonfinite=True)
        if not torch.isfinite(loss) or not torch.isfinite(mother.proposal["pair_evidence"]).all():
            raise RuntimeError("Nonfinite target smoke")
        if mother.proposal["pair_evidence"].shape[-1]!=p["dim"]:
            raise RuntimeError("Wrong real evidence dimension")
        mother.zero_grad(set_to_none=True)
        for hm in (("M0","M5") if m=="M0" else (m,)):
            seed_all(seed)
            head=QPSV(mother,make_spec(p,hm)).to(mc.device)
            head.train();l,_=head(**data);l.backward()
            torch.nn.utils.clip_grad_norm_([x for x in head.parameters() if x.requires_grad],1.,error_if_nonfinite=True)
            if not torch.isfinite(l) or any(x.grad is not None for x in mother.parameters()):
                raise RuntimeError("Nonfinite or frozen gradient leak in smoke")
            print("TARGET SMOKE PASS",m,hm,"shapes",[list(x.shape) for x in out],
                  "peak MiB",round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
            del head
        del mother,loss,out
        torch.cuda.empty_cache()
    print("SMOKE ONLY: fresh target initialization for shapes; not formal source transfer or results.",flush=True)

def worker(p,a):
    if a.phase!="test" and (Path(p["ablation_run_dir"])/"TEST_LOCK.json").exists():
        raise RuntimeError("Training/replay closed after Test lock")
    if a.phase=="mother":train_mother(p,a.row,a.seed)
    elif a.phase=="head":train_head(p,a.row,a.seed)
    elif a.phase=="replay":replay(p,a.kind,a.row,a.seed)
    elif a.phase=="test":test_job(p,a.row,a.seed)

def invoke(p,args,label,seed):
    rd=Path(p["ablation_run_dir"]);log=rd/"logs"/(label+".log");log.parent.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONHASHSEED=str(seed),CUBLAS_WORKSPACE_CONFIG=":4096:8",TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1")
    print("START",label,"log",log,flush=True)
    with open(log,"a",encoding="utf8") as f:
        f.write("\nSTART "+datetime.datetime.now().isoformat()+"\n");f.flush()
        subprocess.run([sys.executable,"-u"]+args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print("DONE",label,flush=True)

def execute(p,phase):
    rd=Path(p["ablation_run_dir"])
    with open(rd/"run.lock","a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if phase=="smoke":
            if (rd/"TEST_LOCK.json").exists():raise RuntimeError("Locked cohort; smoke closed")
            for arm in ARMS:
                invoke(p,["source_pretrain/train_ablation_source.py",str(rd/"PLAN.json"),arm,"--smoke"],"smoke_source_"+arm,p["source_seed"])
            invoke(p,["run_ablation.py","smoke-target",p["run"]],"smoke_target",p["seeds"][0])
            print("ALL GPU SMOKE COMPLETE (no official metrics)",flush=True)
        elif phase=="train-valid":
            if (rd/"TEST_LOCK.json").exists():raise RuntimeError("Test already locked; training closed")
            for arm in ARMS:
                invoke(p,["source_pretrain/train_ablation_source.py",str(rd/"PLAN.json"),arm],"source_"+arm,p["source_seed"])
            for seed in p["seeds"]:
                for m in MOTHERS:
                    invoke(p,["run_ablation.py","worker",p["run"],"mother",m,str(seed)],f"s{seed}_mother_{m}",seed)
                    invoke(p,["run_ablation.py","worker",p["run"],"replay",m,str(seed),"--kind","mothers"],f"s{seed}_replay_mother_{m}",seed)
                for m in HEADS:
                    invoke(p,["run_ablation.py","worker",p["run"],"head",m,str(seed)],f"s{seed}_head_{m}",seed)
                    invoke(p,["run_ablation.py","worker",p["run"],"replay",m,str(seed),"--kind","jobs"],f"s{seed}_replay_head_{m}",seed)
            collect(p,"valid")
            print("ALL VALID COMPLETE; Test is not run. Use seal-test then test.",flush=True)
        elif phase=="seal-test":
            seal(p);print("TEST LOCKED",rd/"TEST_LOCK.json",flush=True)
        elif phase=="test":
            verify_lock(p)
            for seed in p["seeds"]:
                for m in ROWS:
                    invoke(p,["run_ablation.py","worker",p["run"],"test",m,str(seed)],f"s{seed}_test_{m}",seed)
            collect(p,"test")

def status(p):
    rd=Path(p["ablation_run_dir"])
    print("PLAN",p["plan_id"],"seeds",p["seeds"],"Test locked",(rd/"TEST_LOCK.json").exists())
    for arm in ARMS:
        print("source",arm,(rd/"pretrain"/arm/"SPAN_TRANSFER_AUDIT.json").exists())
    for s in p["seeds"]:
        for kind,rs in (("mothers",MOTHERS),("jobs",ROWS)):
            for m in rs:
                d=job(p,kind,m,s)
                print(s,kind,m,"COMPLETE" if (d/"COMPLETE.json").exists() else "NO TRAIN" if m=="D0" else "INCOMPLETE" if d.exists() else "PENDING",
                      "REPLAY" if (d/"REPLAY_COMPLETE.json").exists() else "-","TEST" if (d/"TEST_COMPLETE.json").exists() else "-")

def recover(p,kind,name,seed):
    rd=Path(p["ablation_run_dir"])
    with open(rd/"run.lock","a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (rd/"TEST_LOCK.json").exists():raise RuntimeError("Cannot modify a locked cohort")
        if kind=="pretrain":
            if name not in ARMS:raise ValueError("Invalid source arm")
            d=rd/"pretrain"/name
        else:
            if seed is None:raise ValueError("Specify --seed for a target job")
            d=job(p,kind,name,seed)
        if not d.is_dir() or (d/"COMPLETE.json").exists():raise RuntimeError("Only incomplete, uncompleted jobs may be moved")
        dest=rd/"recovered"/datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")/d.relative_to(rd)
        dest.parent.mkdir(parents=True,exist_ok=False);d.rename(dest)
        print("Preserved incomplete artifacts at",dest)

def main():
    ap=argparse.ArgumentParser();sp=ap.add_subparsers(dest="cmd",required=True)
    a=sp.add_parser("prepare");a.add_argument("run");a.add_argument("--seeds",required=True);a.add_argument("--source-seed",required=True,type=int)
    a.add_argument("--data-dir",required=True)
    a.add_argument("--bert-dir",required=True)
    a.add_argument("--source-dir",required=True)
    for cmd in ("smoke","smoke-target","train-valid","seal-test","test","status"):
        a=sp.add_parser(cmd);a.add_argument("run")
    a=sp.add_parser("worker");a.add_argument("run");a.add_argument("phase",choices=("mother","head","replay","test"))
    a.add_argument("row",choices=ROWS);a.add_argument("seed",type=int);a.add_argument("--kind",choices=("mothers","jobs"),default="jobs")
    a=sp.add_parser("recover");a.add_argument("run");a.add_argument("kind",choices=("mothers","jobs","pretrain"));a.add_argument("row");a.add_argument("--seed",type=int)
    a=ap.parse_args()
    if a.cmd=="prepare":prepare(a);return
    p=plan(a.run,rehash=a.cmd in ("train-valid","seal-test","test"))
    if a.cmd=="worker":worker(p,a)
    elif a.cmd=="status":status(p)
    elif a.cmd=="smoke-target":smoke_target(p)
    elif a.cmd=="recover":recover(p,a.kind,a.row,a.seed)
    else:execute(p,a.cmd)
if __name__=="__main__":main()
