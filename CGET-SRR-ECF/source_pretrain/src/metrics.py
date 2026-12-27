"""Official HiLo OR gate, plus typed-triplet metrics and diagnostics.

Table 2 = independent endpoint predictions and exact pair micro PRF.
Table 4 = per-emotion typed triplet F1; Avg.6/4 are gold-support-weighted.
Gold future pairs remain in the denominator even under the lower-triangle mask.
"""
import hashlib,json
from collections import Counter
import torch

CLASSES=['anger','disgust','fear','joy','sadness','surprise']
TASKS=['Emotion','Cause','Pair']
def prf(p,g):
    p,g=set(p),set(g)
    tp=len(p&g)
    return {'P':100*tp/len(p) if p else 0.,
            'R':100*tp/len(g) if g else 0.,
            'F1':200*tp/(len(p)+len(g)) if p or g else 0.,
            'TP':tp,'Pred':len(p),'Gold':len(g)}
def distance(e,c):
    return 'future' if e<c else 'self' if e==c else 'past1' if e-c==1 else 'past2_3' if e-c<=3 else 'past4plus'
def flatten(report,typed=True):
    r={f'{t}_{m}':report['table2'][t][m] for t in TASKS for m in ('P','R','F1')}
    if typed:r.update(report['table4'])
    return r

class Evaluator:
    def __init__(self,labels,future=False):
        self.labels=labels
        self.inv={v:k for k,v in labels.items()}
        self.future=future
        self.em_p=set(); self.em_g=set();self.ca_p=set();self.ca_g=set()
        self.p=set();self.g=set();self.tp=set();self.tg=set()
        self.pre=set(); self.legal=set(); self.non_neutral_gate=set(); self.non_neutral_typed=set()
        self.cls_p={k:set() for k in labels};self.cls_g={k:set() for k in labels}
        self.speaker={};self.docs=[];self.confusion=Counter()
        self.head=[set(),set()];self.has_heads=False
        self.graph_paths=None
        self.graph_mass=None
        self.graph_rows=0
    def add(self,data,output,heads=None,graph=None):
        pair,e,c,mask=output
        pp=pair.argmax(-1).detach().cpu()
        ee=e.argmax(-1).detach().cpu()
        cc=c.argmax(-1).detach().cpu()
        mask=mask.detach().cpu().bool()
        ge=data['labels'].detach().cpu();gc=data['cause_labels'].detach().cpu()
        h=[x.argmax(-1).detach().cpu() for x in heads] if heads is not None else None
        self.has_heads=self.has_heads or h is not None
        for i,doc in enumerate(data['doc_ids']):
            doc=int(doc); n=int(data['utterance_nums'][i])
            ep=ee[i,:n].tolist(); cp=cc[i,:n].tolist()
            eg=ge[i,:n].tolist(); cg=gc[i,:n].tolist()
            for j,(a,b,x,y) in enumerate(zip(ep,eg,cp,cg)):
                key=(doc,j)
                self.speaker[key]=int(data['speaker_ids'][i,j])
                if a!=0:self.em_p.add(key)
                if b!=0:self.em_g.add(key)
                if x==1:self.ca_p.add(key)
                if y==1:self.ca_g.add(key)
                self.cls_p[self.inv[a]].add(key)
                self.cls_g[self.inv[b]].add(key)
                self.confusion[(self.inv[b],self.inv[a])]+=1
            gold={(doc,int(a),int(b)) for a,b in data['pairs'][i,:int(data['pair_nums'][i])].tolist()}
            self.g|=gold
            self.tg|={(d,a,b,self.inv[eg[a]]) for d,a,b in gold}
            localmask=mask[i,:n,:n]
            if not self.future:localmask=localmask&torch.ones_like(localmask).tril()
            legal={(doc,a,b) for a,b in localmask.nonzero().tolist()}
            self.legal|=(gold&legal)
            pre={(doc,a,b) for a,b in ((pp[i,:n,:n]==1)&localmask).nonzero().tolist()}
            self.pre|=pre
            pred={(d,a,b) for d,a,b in pre if ep[a]==1 or cp[b]==1}
            self.p|=pred
            alt={(d,a,b) for d,a,b in pre if ep[a]!=0 or cp[b]==1}
            self.non_neutral_gate|=alt
            self.non_neutral_typed|={(d,a,b,self.inv[ep[a]]) for d,a,b in alt}
            self.tp|={(d,a,b,self.inv[ep[a]]) for d,a,b in pred}
            if h is not None:
                for k,hh in enumerate(h):
                    self.head[k]|={(doc,a,b) for a,b in ((hh[i,:n,:n]==1)&localmask).nonzero().tolist()
                                   if ep[a]==1 or cp[b]==1}
            self.docs.append({'doc':doc,'emotion':ep,'cause':cp,'pairs':sorted([list(t[1:]) for t in pred])})
        if graph is not None:
            ew,cw=graph.last_weights
            self.graph_paths=graph.role_names
            sums=torch.stack([ew.sum((0,1)),cw.sum((0,1))]).cpu()
            self.graph_mass=sums if self.graph_mass is None else self.graph_mass+sums
            self.graph_rows+=int(data['utterance_nums'].sum())
    def report(self,split='valid'):
        tab2={'Emotion':prf(self.em_p,self.em_g),'Cause':prf(self.ca_p,self.ca_g),'Pair':prf(self.p,self.g)}
        tab4={};sup={};cd={}
        for k in CLASSES:
            gp={t for t in self.tg if t[3]==k}; pp={t for t in self.tp if t[3]==k}
            tab4[k]=prf(pp,gp)['F1'];sup[k]=len(gp)
            cd[k]={'gold':len(gp),'relation_tp':len({t[:3] for t in gp}&self.p),'typed_tp':len(gp&pp),'typed_prf':prf(pp,gp)}
        for key,ks in [('Avg.6',CLASSES),('Avg.4',[k for k in CLASSES if k not in ('fear','disgust')])]:
            tab4[key]=sum(tab4[k]*sup[k] for k in ks)/max(1,sum(sup[k] for k in ks))
        dist={k:prf({p for p in self.p if distance(*p[1:])==k},{g for g in self.g if distance(*g[1:])==k})
              for k in ('self','past1','past2_3','past4plus','future')}
        def group(p):
            d,a,b=p
            if a==b:return 'self'
            return 'same_speaker_inter' if self.speaker[d,a]==self.speaker[d,b] else 'different_speaker_inter'
        groups={k:prf({p for p in self.p if group(p)==k},{p for p in self.g if group(p)==k})
                for k in ('self','same_speaker_inter','different_speaker_inter')}
        digest=hashlib.sha256(json.dumps(sorted(self.docs,key=lambda x:x['doc']),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        r={'split':split,'table2':tab2,'table4':tab4,'table4_gold_support':sup,
           'tail_macro':(tab4['fear']+tab4['disgust'])/2,
           'macro6_unweighted':sum(tab4[k] for k in CLASSES)/6,
           'class_diagnostics':cd,'utterance_confusion':{a:{b:self.confusion[(a,b)] for b in self.labels} for a in self.labels},'emotion_utterance_classes':{k:prf(self.cls_p[k],self.cls_g[k]) for k in self.labels},
           'distance':dist,'relation_groups':groups,
           'pair_diagnostics':{'mask_fn':len(self.g-self.legal),'classifier_fn':len(self.legal-self.pre),
                               'gate_fn':len((self.g&self.pre)-self.p),'pre_gate':prf(self.pre,self.g)},
           'head_after_official_gate':({'biaffine':prf(self.head[0],self.g),'rope':prf(self.head[1],self.g)} if self.has_heads else None),
           'prediction_sha256':digest,
           'counterfactual_non_neutral_gate':{'Pair':prf(self.non_neutral_gate,self.g),
              'typed_f1':{k:prf({t for t in self.non_neutral_typed if t[3]==k},{t for t in self.tg if t[3]==k})['F1'] for k in CLASSES}}}
        if self.graph_mass is not None:
            r['path_attention']={role:dict(zip(self.graph_paths,(self.graph_mass[i]/max(1,self.graph_rows)).tolist()))
                                 for i,role in enumerate(('emotion','cause'))}
        return r
