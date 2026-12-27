"""Build local source-domain training inputs using the corpus/tokenizer routine.

No preprocessed dataset or historical input fingerprints are bundled.
Run this script in a fresh process to isolate source_pretrain/src.
"""
import argparse
import collections
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from src.corpus import prepare_corpus
from src.source_data import tokenize_doc

ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ecdaily-zip",required=True,type=Path)
    ap.add_argument("--data-dir",required=True,type=Path)
    ap.add_argument("--bert-dir",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args()
    out=a.output.absolute()
    if out.exists() or out.is_symlink():
        raise SystemExit("Refusing to overwrite "+str(out))
    spec=json.loads((ROOT.parent/"input_schema.json").read_text())
    for name in spec["ecf_files"][:3]:
        if not (a.data_dir/name).is_file():
            raise FileNotFoundError(name)
    if not a.ecdaily_zip.is_file():
        raise FileNotFoundError(a.ecdaily_zip.name)
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=out.name+".building-",dir=str(out.parent)))
    try:
        clean,ecf,audit=prepare_corpus(a.ecdaily_zip,a.data_dir)
        tok=AutoTokenizer.from_pretrained(str(a.bert_dir),use_fast=False,local_files_only=True)
        for name,rows in [("train",clean["train"]),("valid",clean["valid"]),("ecf_train",ecf)]:
            dest=tmp/(name+".jsonl")
            counts=collections.Counter()
            with dest.open("w",encoding="utf-8") as f:
                for d in rows:
                    r=tokenize_doc(d,tok,spec["source_cap"])
                    counts.update({"docs":1,"mapped_spans":len(r["token_spans"]),"lost_spans":len(r["lost_spans"]),"partial_spans":r["partial_spans"],"wordpieces_total":r["wordpieces_total"],"wordpieces_retained":sum(map(len,r["ids"]))})
                    f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
            audit.setdefault("tokenization",{})[name]=dict(counts)
            print("PREPARED",name,dict(counts),flush=True)
        source=np.asarray(audit["clean"]["train"]["class_counts"],dtype=float)
        target=np.asarray(audit["ecf_train_class_counts"],dtype=float)
        audit["class_weights"]=np.clip(np.sqrt((target/target.sum())/(source/source.sum()+1e-8)),.5,3).tolist()
        dest=tmp/"cleaning_audit.json"
        dest.write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise RuntimeError("Output appeared during generation")
        os.rename(tmp,out)
        print("LOCAL SOURCE INPUTS PREPARED",out,flush=True)
    except Exception:
        shutil.rmtree(tmp,ignore_errors=True)
        raise

if __name__=="__main__":
    main()
