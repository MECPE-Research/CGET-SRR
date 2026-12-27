"""Construct a read-only-by-convention BERT view of the required files."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--bert-dir",required=True,type=Path)
    ap.add_argument("--output",default=ROOT/"local_inputs/bert-base-cased",type=Path)
    a=ap.parse_args()
    origin=a.bert_dir.resolve(strict=True)
    out=a.output.absolute()
    spec=json.loads((ROOT/"input_schema.json").read_text())
    names=sorted(spec["bert_files"])
    if not names or out.resolve()==origin:
        raise SystemExit("Select a separate output directory.")
    for name in names:
        if not (origin/name).is_file():
            raise SystemExit("Missing required BERT file: "+str(origin/name))
    out.mkdir(parents=True,exist_ok=True)
    extras=[x.name for x in out.iterdir() if x.name not in names]
    if extras:
        raise SystemExit("Unexpected files in output directory: "+str(extras))
    for name in names:
        f=out/name; src=(origin/name).resolve()
        if f.exists() or f.is_symlink():
            if f.resolve()!=src:
                raise SystemExit("Existing target differs: "+str(f))
        else:
            f.symlink_to(src)
    print("Local BERT view:",out)
    print("Local SHA-256 fingerprints are recorded in run_ablation.py prepare.")

if __name__=="__main__":
    main()
