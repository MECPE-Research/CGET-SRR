"""Immutable cohort, input identity, code identity and artifact receipts."""
import argparse, hashlib, json, math, os, re, shutil, sys, platform, importlib.metadata
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parent
ARMS=("decoupled_soft","decoupled_pair_only","shared_soft")
MAIN_ROWS=("M0","M1","M2","M3","M4","M7","M8","M5","M6","D0")
ROLE_ROWS=("M0","R1","R2","R3","R4")
ROWS=MAIN_ROWS+ROLE_ROWS[1:]
HEADS=tuple(m for m in ROWS if m!="D0")
MOTHERS=tuple(m for m in HEADS if m!="M5")
TRANSFER_PREFIXES=("bert.","lstm.","fusion.","speaker_attention.",
                   "reply_attention.","global_attention.","evidence.")
LABELS={'neutral':0,'surprise':1,'anger':2,'sadness':3,'joy':4,'disgust':5,'fear':6}

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def checkpoint(p,obj):
    p=Path(p);tmp=p.with_suffix(".tmp");torch.save(obj,tmp);os.replace(tmp,p)
def load_ck(p):return torch.load(p,map_location="cpu")
def rundir(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",name):raise ValueError("Invalid run name")
    return ROOT/"runs"/name
def job(p,kind,row,seed):
    if kind not in ("mothers","jobs") or seed not in p["seeds"]:raise ValueError("Unknown job")
    allowed=MOTHERS if kind=="mothers" else ROWS
    if row not in allowed:raise ValueError("Unknown row")
    return Path(p["ablation_run_dir"])/kind/("s"+str(seed))/row
def row(p,name):
    return next(r for r in p["rows"] if r["id"]==name)
def source_arm(p,name):
    s=row(p,name)["source_supervision"]
    return {"span_pair":ARMS[0],"pair_only":ARMS[1],
            "shared_span_pair":ARMS[2],"none":None}[s]

def transfer_prefixes(p,name):
    mode=row(p,name)["transfer_mode"]
    return {"full":TRANSFER_PREFIXES,"encoder":TRANSFER_PREFIXES[:-1],"none":()}[mode]
def code_identity():
    files=list((ROOT/"src").glob("*.py"))+list((ROOT/"source_pretrain/src").glob("*.py"))
    files += [ROOT/x for x in ("run_ablation.py","ablation_protocol.py","ablation_matrix.json",
                              "input_schema.json","presets.py","qpsv_presets.py","qpsv_protocol.py",
                              "run_qdcm.py","launch_ablation.sh","run_parallel.py",
                              "src/config.yaml","source_pretrain/src/config.yaml",
                              "source_pretrain/source_train.py","source_pretrain/run_experiment.py",
                              "source_pretrain/train_ablation_source.py","source_pretrain/prepare_source_data.py",
                              "tools/prepare_bert.py")]
    return digest({str(x.relative_to(ROOT)):sha(x) for x in sorted(files)})
def fingerprint(f):
    f=Path(f).resolve(strict=True)
    if not f.is_file():raise ValueError("Not a file: "+str(f))
    s=f.stat();return dict(path=str(f),size=s.st_size,mtime_ns=s.st_mtime_ns,sha256=sha(f))
def software():
    r={"python":platform.python_version(),"torch":str(torch.__version__),"torch_cuda":torch.version.cuda}
    for k in ("transformers","numpy","scikit-learn","PyYAML","tokenizers","safetensors"):
        try:r[k]=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:r[k]=None
    return r
def prepare(a):
    d=rundir(a.run)
    if d.exists():raise RuntimeError("Run already exists. Use its existing PLAN or a new name.")
    seeds=[int(s) for s in a.seeds.split(",")]
    if not seeds or len(set(seeds))!=len(seeds) or any(not 0<=s<2**32 for s in seeds):raise ValueError("Bad seeds")
    if not 0 <= a.source_seed < 2**32:
        raise ValueError("Invalid source seed")
    spec=read(ROOT/"input_schema.json")
    if not torch.cuda.is_available():raise RuntimeError("CUDA GPU required for ECF training")
    if not software()["transformers"]:raise RuntimeError("Transformers environment required")
    ds=Path(a.data_dir).resolve(strict=True);bert=Path(a.bert_dir).resolve(strict=True)
    src=Path(a.source_dir).resolve(strict=True)
    files={}
    # Record local fingerprints before training; no historical private fingerprints
    # are shipped or implied to match the user's independently obtained files.
    required={**{"data/dataset/"+n:ds/n for n in spec["ecf_files"]},
              **{"bert-base-cased/"+n:bert/n for n in spec["bert_files"]},
              **{k:src/n for k,n in spec["source_files"].items()}}
    for key,f in required.items():
        print("VERIFY LOCAL INPUT",key,flush=True)
        files[key]=fingerprint(f)
    bert_names=set(spec["bert_files"])
    for f in bert.iterdir():
        if f.is_file() and f.name not in bert_names and f.name not in ("README.md","LICENSE",".gitattributes"):
            raise RuntimeError("Untracked BERT resource; use tools/prepare_bert.py: "+f.name)
    audit=read(src/spec["source_files"]["cleaning_audit"])
    weights=[float(x) for x in audit["class_weights"]]
    if len(weights)!=len(LABELS) or any(not math.isfinite(w) or not .5<=w<=3. for w in weights):
        raise ValueError("Invalid local source class weights; rerun source preprocessing")
    source=audit["clean"]["train"]["class_counts"]
    target=audit["ecf_train_class_counts"]
    if len(source)!=len(LABELS) or len(target)!=len(LABELS) or min(source+target)<0 or not sum(source) or not sum(target):
        raise ValueError("Invalid local class counts")
    expected=[min(3.,max(.5,math.sqrt((t/sum(target))/(s/sum(source)+1e-8)))) for s,t in zip(source,target)]
    if any(abs(x-y)>1e-10 for x,y in zip(weights,expected)):
        raise ValueError("Local class weight formula mismatch")
    d.parent.mkdir(exist_ok=True)
    estimate=(len(MOTHERS)*len(seeds)*.9+len(ARMS)*.9+8)*2**30
    if shutil.disk_usage(d.parent).free<estimate:
        raise RuntimeError("Insufficient free disk for conservative estimate "+str(round(estimate/2**30,1))+" GiB")
    p=dict(protocol_version="ecf-coupled-ablation-v2",run=a.run,ablation_run_dir=str(d),
           seeds=seeds,seed=seeds[0],epochs=spec["target_epochs"],head_epochs=spec["head_epochs"],batch_size=spec["target_batch_size"],dim=spec["evidence_dim"],
           modality="all",source_seed=a.source_seed,source_steps=spec["source_steps"],
           source_batch_size=spec["source_batch_size"],source_cap=spec["source_cap"],
           source_class_weights=weights,
           data_dir=str(ds),bert_dir=str(bert),source_dir=str(src),inputs=files,
           new_sources=list(ARMS),imported_sources=[],
           rows=read(ROOT/"ablation_matrix.json"),code_id=code_identity(),
           torch_version=str(torch.__version__),software=software(),mother_preset="q_nt_cos",
           head_preset="edit",source_presets={ARMS[0]:{"span_weight":.15,"decouple":True},
                                          ARMS[1]:{"span_weight":0.,"decouple":True},
                                          ARMS[2]:{"span_weight":.15,"decouple":False}},
           selection="maximum Valid Pair F1; earliest epoch on tie; no Test selection",
           transfer_prefixes=list(TRANSFER_PREFIXES),head_mode="frozen_cached",
           notes="ECF label-1 OR gate and corrected padding; caller-supplied source seed shared across target seeds; local input fingerprints.")
    p["plan_id"]=digest(p);d.mkdir()
    save(d/"PLAN.json",p)
    print("PLAN READY",p["plan_id"],"sources",len(ARMS),"mothers",len(MOTHERS)*len(seeds),"heads",len(HEADS)*len(seeds),"free GiB",round(shutil.disk_usage(d).free/2**30,1),flush=True)
    return p
def plan(name,rehash=False):
    p=read(rundir(name)/"PLAN.json")
    q=dict(p);h=q.pop("plan_id")
    if p["protocol_version"]!="ecf-coupled-ablation-v2":
        raise RuntimeError("Use a new v2 run, not a previous eight-row PLAN")
    if digest(q)!=h or p["code_id"]!=code_identity():raise RuntimeError("Plan or source code changed")
    if p["software"]!=software():raise RuntimeError("Software environment changed")
    if p["rows"]!=read(ROOT/"ablation_matrix.json"):raise RuntimeError("Ablation matrix changed")
    for x in p["inputs"].values():
        f=Path(x["path"]);s=f.stat()
        if (s.st_size,s.st_mtime_ns)!=(x["size"],x["mtime_ns"]) or (rehash and sha(f)!=x["sha256"]):
            raise RuntimeError("Input changed: "+str(f))
    return p
def source_receipt(p,arm):
    d=Path(p["ablation_run_dir"])/"pretrain"/arm
    r=read(d/"COMPLETE.json");g=read(d/"SPAN_TRANSFER_AUDIT.json")
    if (r["plan_id"],r["source"],r["steps"],r["source_seed"])!=(p["plan_id"],arm,p["source_steps"],p["source_seed"]):
        raise RuntimeError("Source identity mismatch")
    for k,f in (("checkpoint_sha256","source.pt"),("history_sha256","history.json"),("valid_sha256","valid.json")):
        if sha(d/f)!=r[k]:raise RuntimeError("Source artifact changed: "+str(d/f))
    if g["source_receipt"]!=r:raise RuntimeError("Source gradient receipt mismatch")
    # Recompute receipt values from the hashed source history, not just the
    # separately written audit JSON. Source logs store sums within intervals.
    hist=read(d/"history.json")
    sums={k:sum(x["diag"].get(k,0.) for x in hist)
          for k in ("source_gradient_probe_n","span_grad_transferred_params_max",
                    "span_grad_implicit_q","span_grad_implicit_k")}
    if g["source"]!=arm or sums!=g["gradient_probe_sums"] or sums["source_gradient_probe_n"]<=0:
        raise RuntimeError("Span probe receipt mismatch")
    v=sums["span_grad_transferred_params_max"]
    q,k=sums["span_grad_implicit_q"],sums["span_grad_implicit_k"]
    if (arm==ARMS[1] and v!=0) or (arm!=ARMS[1] and v<=0):
        raise RuntimeError("Span encoder gradient audit failed")
    if (arm==ARMS[2] and (q<=0 or k<=0)) or (arm!=ARMS[2] and (q!=0 or k!=0)):
        raise RuntimeError("Span Q/K gradient audit failed")
    return r
def expected_source(p,name):
    arm=source_arm(p,name)
    return None if arm is None else source_receipt(p,arm)["checkpoint_sha256"]
def receipt(p,d,kind,rowid,seed):
    r=read(d/"COMPLETE.json")
    if (r["plan_id"],r["kind"],r["row"],r["seed"])!=(p["plan_id"],kind,rowid,seed):raise RuntimeError("Wrong job receipt")
    for k,f in (("checkpoint_sha256","best.pt"),("valid_sha256","best_valid.json"),("history_sha256","history.json")):
        if r[k]!=sha(d/f):raise RuntimeError("Changed job artifact "+str(d/f))
    if not r["passed"]:raise RuntimeError("Incomplete replay")
    return r
def all_receipts(p):
    result={}
    for seed in p["seeds"]:
        for m in MOTHERS:
            d=job(p,"mothers",m,seed);r=receipt(p,d,"mothers",m,seed)
            if r["source_sha256"]!=expected_source(p,m):raise RuntimeError("Mother source drift")
            result[f"mothers/s{seed}/{m}"]=r
        for m in HEADS:
            d=job(p,"jobs",m,seed);r=receipt(p,d,"jobs",m,seed)
            parent=result[f"mothers/s{seed}/{row(p,m)['mother']}"]
            if r["mother_sha256"]!=parent["checkpoint_sha256"]:raise RuntimeError("Head mother drift")
            result[f"jobs/s{seed}/{m}"]=r
    return result
def seal(p):
    d=Path(p["ablation_run_dir"])
    s={a:source_receipt(p,a) for a in ARMS}
    # Require separate process replays of every training job.
    rec=all_receipts(p)
    for k,r in rec.items():
        a=read(d/k/"REPLAY_COMPLETE.json")
        if a["checkpoint_sha256"]!=r["checkpoint_sha256"] or a["prediction_sha256"]!=r["prediction_sha256"] or a["replay_report_sha256"]!=sha(d/k/"replay_valid.json") or not a["passed"]:
            raise RuntimeError("Independent replay not verified: "+k)
    lock=dict(plan_id=p["plan_id"],sources=s,jobs=rec,policy="All Valid-selected checkpoints locked before new Test")
    f=d/"TEST_LOCK.json"
    if f.exists() and read(f)!=lock:raise RuntimeError("Existing Test lock differs")
    if not f.exists():save(f,lock)
    return lock
def verify_lock(p):
    f=Path(p["ablation_run_dir"])/"TEST_LOCK.json"
    if not f.exists():raise RuntimeError("Test forbidden before seal")
    return seal(p)
