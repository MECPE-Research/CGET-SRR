"""Four-GPU orchestration of the original unified ECF worker commands.

No model, optimizer, selection or evaluation code is changed. Every worker
runs in a fresh process with one physical GPU visible as logical cuda:0.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
ARMS=("decoupled_soft","decoupled_pair_only","shared_soft")

def phases(run,seeds,rows,phase,source_seed=None):
    ids=[r["id"] for r in rows]
    heads=[i for i in ids if i!="D0"]
    mothers=[i for i in heads if i!="M5"]
    sources=[("source_"+a,source_seed,["source_pretrain/train_ablation_source.py",str(ROOT/"runs"/run/"PLAN.json"),a]) for a in ARMS]
    def workers(mode,kind,items):
        return [("s{}_{}_{}_{}".format(s,mode,kind,i),s,
                 ["run_ablation.py","worker",run,mode,i,str(s)]+(["--kind",kind] if mode=="replay" else []))
                for s in seeds for i in items]
    if phase=="train-valid":
        return [("sources",sources),
                ("mothers",workers("mother","mothers",mothers)),
                ("mother replay",workers("replay","mothers",mothers)),
                ("heads",workers("head","jobs",heads)),
                ("head replay",workers("replay","jobs",heads))]
    return [("test",workers("test","jobs",ids))]

def gpu_check(gpus,min_free):
    cmd=["nvidia-smi","--query-gpu=index,name,memory.free","--format=csv,noheader,nounits"]
    result=subprocess.check_output(cmd,universal_newlines=True)
    found={}
    for line in result.splitlines():
        i,name,free=[x.strip() for x in line.split(",",2)]
        found[i]=(name,int(free))
    for gpu in gpus:
        if gpu not in found:
            raise RuntimeError("GPU not found: "+gpu)
        name,free=found[gpu]
        print("GPU",gpu,name,"free MiB",free,flush=True)
        if free<min_free:
            raise RuntimeError("GPU "+gpu+" has insufficient free memory; do not start competing jobs.")

def launch(p,run,tasks,gpus):
    rd=Path(p["ablation_run_dir"])
    logdir=rd/"logs";logdir.mkdir(exist_ok=True)
    pending=list(tasks);active={};failures=[]
    try:
        while pending or active:
            if not failures:
                for gpu in gpus:
                    if gpu in active or not pending:
                        continue
                    label,seed,args=pending.pop(0)
                    if label.startswith("source_"):
                        seed=p["source_seed"]
                    log=logdir/(label+".log")
                    f=log.open("a",encoding="utf-8")
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER="PCI_BUS_ID",
                             PYTHONHASHSEED=str(seed),CUBLAS_WORKSPACE_CONFIG=":4096:8",
                             TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1")
                    f.write("\nSTART "+datetime.datetime.now().isoformat()+" GPU "+gpu+"\n");f.flush()
                    try:
                        child=subprocess.Popen([sys.executable,"-u"]+args,cwd=str(ROOT),env=env,
                                               stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    except Exception:
                        f.close();raise
                    active[gpu]=(label,child,f,log)
                    print("START",gpu,label,"PID",child.pid,"log",log,flush=True)
            for gpu,(label,child,f,log) in list(active.items()):
                code=child.poll()
                if code is None:continue
                f.close();del active[gpu]
                print("EXIT",gpu,label,code,flush=True)
                if code:
                    failures.append((label,code,str(log)))
            if failures and not active:
                raise RuntimeError("Worker failed; no further jobs launched. Inspect logs: "+str(failures))
            if active:time.sleep(1)
    finally:
        # Cancel only subprocess groups created by this scheduler, never other users' jobs.
        for label,child,f,log in active.values():
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for label,child,f,log in active.values():
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait()
            finally:f.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=["train-valid","test"])
    ap.add_argument("run")
    ap.add_argument("--gpus",default="0")
    ap.add_argument("--min-free-mib",type=int,default=18000)
    ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--seeds",help="Required for dry-run only; actual seeds come from the local PLAN.json.")
    a=ap.parse_args()
    gpus=[s.strip() for s in a.gpus.split(",")]
    if not gpus or not all(s.isdigit() for s in gpus) or len(set(gpus))!=len(gpus) or a.min_free_mib<0:
        ap.error("Provide unique numeric GPU indices and nonnegative memory limit.")
    if a.dry_run:
        rows=json.loads((ROOT/"ablation_matrix.json").read_text())
        if not a.seeds:ap.error("--seeds is required with --dry-run")
        seeds=[int(s) for s in a.seeds.split(",")]
        if not seeds or len(set(seeds))!=len(seeds) or any(not 0<=s<2**32 for s in seeds):ap.error("Bad seeds")
        for stage,jobs in phases(a.run,seeds,rows,a.phase):
            print(stage,len(jobs),"jobs",flush=True)
        print("DRY RUN — no CUDA or data accessed.")
        return
    # Import exactly the existing runner only for metadata, lock and collection.
    import run_ablation as original
    p=original.plan(a.run,rehash=True)
    rd=Path(p["ablation_run_dir"])
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    with (rd/"run.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.phase=="train-valid":
            if (rd/"TEST_LOCK.json").exists():
                raise RuntimeError("Test already locked; training closed")
        else:
            original.verify_lock(p)
        print("Scheduler SHA-256:",hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),flush=True)
        for stage,tasks in phases(a.run,p["seeds"],p["rows"],a.phase,p["source_seed"]):
            print("STAGE",stage,len(tasks),flush=True)
            gpu_check(gpus,a.min_free_mib)
            launch(p,a.run,tasks,gpus)
        original.collect(p,"valid" if a.phase=="train-valid" else "test")
        print("ALL COMPLETE",a.phase,flush=True)

if __name__=="__main__":
    main()
