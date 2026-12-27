"""Source-only entry; separate process isolates the original CETL src imports."""
import argparse,json
from pathlib import Path
from source_train import run
from run_experiment import source_path,source_receipt,save

ARMS=("decoupled_soft","decoupled_pair_only","shared_soft")

def finalize_source(p,arm):
    out=source_path(p,arm)
    receipt=source_receipt(p,arm)
    hist=json.loads((out/"history.json").read_text())
    sums={k:sum(x["diag"].get(k,0.) for x in hist)
          for k in ("source_gradient_probe_n","span_grad_transferred_params_max",
                    "span_grad_implicit_q","span_grad_implicit_k")}
    if sums["source_gradient_probe_n"]<=0:
        raise RuntimeError("Missing source gradient probes")
    g=sums["span_grad_transferred_params_max"]
    q,k=sums["span_grad_implicit_q"],sums["span_grad_implicit_k"]
    if arm=="decoupled_pair_only":
        if g!=0 or q!=0 or k!=0:raise RuntimeError("Unexpected weighted span gradient")
    elif g<=0:
        raise RuntimeError("No span gradient to sampled transferable encoder weights")
    if arm=="shared_soft":
        if q<=0 or k<=0:raise RuntimeError("No span gradient to shared evidence Q/K")
    elif q!=0 or k!=0:
        raise RuntimeError("Unexpected direct span gradient to decoupled evidence Q/K")
    stats={}
    for name in ("shared_h","shared_token","implicit_q","implicit_k"):
        n=sum(x["diag"].get("task_span_cos_n_"+name,0.) for x in hist)
        c=sum(x["diag"].get("task_span_cos_"+name,0.) for x in hist)
        conflicts=sum(x["diag"].get("task_span_conflict_n_"+name,0.) for x in hist)
        stats[name]=dict(defined_probes=int(n),mean_cosine=c/n if n else None,
                         conflict_fraction=conflicts/n if n else None)
    save(out/"SPAN_TRANSFER_AUDIT.json",
        {"source":arm,"gradient_probe_sums":sums,"gradient_alignment":stats,
         "statement":"Sampled loss-specific gradients; explicit independent head is not transferred. Shared arm supervises the transferred Q/K directly.",
         "source_receipt":receipt})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("plan");ap.add_argument("arm",choices=ARMS)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    p=json.loads(Path(a.plan).read_text(encoding="utf-8"))
    if p["protocol_version"]!="ecf-coupled-ablation-v2":
        raise ValueError("Wrong plan protocol")
    out=source_path(p,a.arm)
    if not a.smoke and out.exists() and not (out/"COMPLETE.json").exists():
        raise RuntimeError("Incomplete source job; preserve it with recover: "+str(out))
    if a.smoke:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="ecf_source_smoke_") as tmp:
            q=dict(p,ablation_run_dir=tmp)
            run(q,a.arm,allow_cpu=False,smoke=True)
    else:
        run(p,a.arm,allow_cpu=False,smoke=False)
        finalize_source(p,a.arm)
if __name__=="__main__":main()
