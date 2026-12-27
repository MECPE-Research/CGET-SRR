"""Canonical prediction digest helper."""
import hashlib, json

def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,default=lambda x:x.item()).encode()).hexdigest()
