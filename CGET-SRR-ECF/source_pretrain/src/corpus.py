"""ECDaily reader and train-only decontamination. No author code is executed.
Group rules transcribed from ECPE-roberta/processors.py:get_true_subset.
"""
import re, json, zipfile, unicodedata, hashlib
from pathlib import Path
from collections import Counter, defaultdict
LABELS={'neutral':0,'surprise':1,'anger':2,'sadness':3,'joy':4,'disgust':5,'fear':6}
MAP={'other':'neutral','happiness':'joy'}
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def textkey(d):return norm(' '.join(d['lines']))
def shingles(d):
    w=re.findall(r'\w+',unicodedata.normalize('NFKC',' '.join(d['lines'])).casefold())
    if len(w)<20:return set()
    return set(zip(w,w[1:],w[2:]))
def group_indices(types,ids,k):
    if k<=1:return [[0]] if k else []
    t=[x.split(';') for x in types.translate(str.maketrans({'2':'1','3':'4','5':'4'})).split(',')]
    kinds={x for v in t for x in v};depth=list(map(len,t))
    if max(depth)==1 or len(kinds)==1:
        if len(kinds)!=1:return None
        return [list(range(len(t)))] if kinds=={'1'} else [[i] for i in range(len(t))]
    if ids:
        g=defaultdict(list)
        for i,x in enumerate(ids.split(',')):g[x].append(i)
        return list(g.values())
    if all(x[0]=='1' for x in t):return [list(range(len(t)))]+[[i] for i,x in enumerate(depth) if x==2]
    if min(depth)==1 and max(depth)<=2:return [[i] for i,x in enumerate(depth) if x==1]+[[i for i,x in enumerate(depth) if x==2]]
    return None

def parse(text):
    lines=text.splitlines();at=0;docs=[]
    while at<len(lines) and lines[at].strip()!='end':
        if not lines[at].strip():at+=1;continue
        idx,orig,nrows,_=map(int,lines[at].split(','));words=lines[at+1].strip().split(' ');emo=[LABELS[MAP.get(x,x)] for x in lines[at+2].strip().split(',')];sp=lines[at+3].strip().split(',');end=list(map(int,lines[at+4].split(',')));starts=[0]+[x+1 for x in end[:-1]];n=len(end)
        assert len(emo)==len(sp)==n and end[-1]+1==len(words) and all(l<=r for l,r in zip(starts,end)),(idx,'utterance bounds')
        utter=[words[l:r+1] for l,r in zip(starts,end)];spans=[];groups=[];bad=[];seen=set()
        for row in lines[at+5:at+5+nrows]:
            v=row.split(' | ');i=int(v[0]);assert i not in seen and 0<=i<n;seen.add(i);local=[]
            for a in v[3:]:
                if not a.strip():continue
                j,lr,txt=a.split(';',2);j=int(j);l,r=map(int,lr.split(','));assert 0<=j<n and starts[j]<=l<=r<=end[j] and ' '.join(words[l:r+1])==txt,(idx,i,a)
                local.append([i,j,l-starts[j],r-starts[j]])
            spans+=local
            if local:
                g=group_indices(v[1],v[2],len(local))
                if not g or {x for group in g for x in group}!=set(range(len(local))) or any(not group for group in g):bad.append(i);continue
                # Whole group must be legal; never turn a truncated group into a positive.
                if any(x[1]>i for x in local):bad.append(i);continue
                groups += [[i,sorted({local[k][1] for k in group})] for group in g]
        pairs=sorted({(i,j) for i,j,l,r in spans});known=[e==0 or any(a==i and b<=i for a,b in pairs) for i,e in enumerate(emo)]
        # If there is any unannotated emotional target, do not assert that other
        # utterances are definitely non-causes in the source dialogue.
        cause_pos={j for i,j in pairs};complete=all(known)
        speakers={s:i for i,s in enumerate(dict.fromkeys(sp))}
        docs.append(dict(id=idx,original_id=orig,lines=[' '.join(u) for u in utter],words=utter,labels=emo,speakers=[speakers[s] for s in sp],pairs=pairs,known=known,cause_known=[complete or j in cause_pos for j in range(n)],spans=spans,groups=groups,group_bad=bad))
        at+=5+nrows
    return docs

class NearIndex:
    def __init__(self,docs):
        self.exact=set();self.ids=set();self.post=defaultdict(list);self.sizes=[]
        for d in docs:self.add(d)
    def add(self,d):
        self.exact.add(textkey(d));self.ids.add(d.get('original_id'));s=shingles(d);k=len(self.sizes);self.sizes.append(len(s))
        for w in s:self.post[w].append(k)
    def match(self,d,ids=False):
        if textkey(d) in self.exact:return 'exact'
        if ids and d.get('original_id') in self.ids:return 'id'
        s=shingles(d)
        if not s:return None
        cnt=Counter(k for w in s for k in self.post.get(w,()))
        for k,c in cnt.items():
            if c/(len(s)+self.sizes[k]-c)>=.85:return 'near'
        return None

def sig(d):return json.dumps([d['labels'],d['speakers'],d['pairs'],d['spans'],d['groups'],d['group_bad']],sort_keys=True)
def ecf_records(path):
    lines=Path(path).read_text().splitlines();at=0;out=[]
    while at<len(lines):
        doc,n=map(int,lines[at].split());p=[list(map(lambda x:int(x)-1,m)) for m in re.findall(r'\((\d+)\s*,\s*(\d+)\)',lines[at+1])];rows=[x.split(' | ') for x in lines[at+2:at+2+n]];s={x:i for i,x in enumerate(dict.fromkeys(x[1] for x in rows))};texts=[x[3] for x in rows]
        out.append(dict(id=doc,lines=texts,words=[x.split() for x in texts],labels=[LABELS[x[2]] for x in rows],speakers=[s[x[1]] for x in rows],pairs=p,known=[True]*n,cause_known=[True]*n,spans=[],groups=[],group_bad=[]));at+=n+2
    return out

def stats(ds):
    return dict(dialogues=len(ds),utterances=sum(len(d['lines']) for d in ds),legal_pairs=sum(sum(j<=i for i,j in d['pairs']) for d in ds),spans=sum(len(d['spans']) for d in ds),multi_groups=sum(sum(len(g)>1 for _,g in d['groups']) for d in ds),unknown_targets=sum(sum(not x for x in d['known']) for d in ds),bad_group_targets=sum(len(d['group_bad']) for d in ds),class_counts=[sum(d['labels'].count(k) for d in ds) for k in range(7)])
def prepare_corpus(archive,ecf_dir):
    with zipfile.ZipFile(archive) as z:
        data={s:parse(z.read(next(x for x in z.namelist() if x.endswith('/dataset/'+s+'.txt') and x.count('/')==2)).decode('utf-8-sig')) for s in ('train','valid','test')}
    # ECF held-out text is used ONLY to remove external overlapping text, not its labels.
    ecf={s:ecf_records(Path(ecf_dir)/(s+'.txt')) for s in ('train','valid','test')};ei=NearIndex([d for ds in ecf.values() for d in ds]);hold=NearIndex(data['valid']+data['test']);test=NearIndex(data['test']);audit={'raw':{s:stats(v) for s,v in data.items()},'drops':{}};clean={}
    for split,blocked in [('train',hold),('valid',test)]:
        cnt=Counter();buckets=defaultdict(list)
        for d in data[split]:
            why=ei.match(d) or blocked.match(d,ids=True)
            if why:cnt['external_or_heldout_'+why]+=1;continue
            buckets[textkey(d)].append(d)
        chosen=[];idx=NearIndex([])
        for ds in buckets.values():
            if len({sig(d) for d in ds})>1:cnt['conflicting_exact']+=len(ds);continue
            cnt['duplicate_exact']+=len(ds)-1;d=ds[0]
            why=idx.match(d,ids=True)
            if why:cnt['within_'+why]+=1;continue
            idx.add(d);chosen.append(d)
        clean[split]=chosen;audit['drops'][split]=dict(cnt)
    audit['clean']={s:stats(v) for s,v in clean.items()};audit['ecf_train_class_counts']=stats(ecf['train'])['class_counts'];audit['policy']='Exact NFKC alphanumeric normalized text; original ECD ID; word trigram Jaccard >= .85 for >=20 words. No semantic duplicate guarantee. Source train excluded all original ECD valid/test and ECF texts; source valid excluded ECD test and ECF texts. Conflicting exact groups excluded. Near duplicates within split retain first.'
    if not clean['train'] or not clean['valid']:raise ValueError('Empty cleaned source split')
    return clean,ecf['train'],audit
