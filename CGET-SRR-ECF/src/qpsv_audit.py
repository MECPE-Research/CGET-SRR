import math
from collections import defaultdict
import torch
from run_qdcm import Audit
from src.metrics import table2,table4,score_pairs,CATEGORIES
from src.qpsv_model import gold_matrix
from qpsv_protocol import digest

def move(data,device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in data.items()}
def cpu(data):
    return {k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in data.items()}

class FusionAudit(Audit):
    def re_init(self):
        super().re_init()
        self.raw=set();self.pair_only=set();self.raw_emo={};self.raw_cause={};self.final_cause={}
        self.doc_records=[];self.coverage=defaultdict(int);self.set_counts=defaultdict(int);self.count_sum=0.
        self.count_rows=0;self.action=defaultdict(int)
    def add_output(self,data,out):
        super().add_output(data,out)
        raw,em,ca,legal=self.model.last_raw
        re=em.argmax(-1);rc=ca.argmax(-1);fe=out[1].argmax(-1);fc=out[2].argmax(-1)
        raw_gate=re.eq(1)[:,:,None]|rc.eq(1)[:,None,:]
        fin_gate=fe.eq(1)[:,:,None]|fc.eq(1)[:,None,:]
        rp=raw.argmax(-1).eq(1)&legal
        pp=out[0].argmax(-1).eq(1)&legal
        g=gold_matrix(data,legal).bool()&legal
        rawpred=rp&raw_gate;pairpred=pp&raw_gate;final=pp&fin_gate
        info=self.model.last_info
        self.coverage['legal_gold']+=int(g.sum());self.coverage['raw_pre_gate_fn']+=int((g&~rp).sum())
        self.coverage['raw_pre_gate_fp']+=int((rp&~g).sum())
        if info is not None:
            scope=info['scope'];self.coverage['scope_gold']+=int((scope&g).sum())
            self.coverage['scope_fn']+=int((scope&g&~rp).sum());self.coverage['scope_fp']+=int((scope&rp&~g).sum())
            self.coverage['remote_selected_gold']+=int((info['remote']&g).sum())
            self.coverage['remote_selected_candidates']+=int(info['remote'].sum())
            self.coverage['remote_missed_gold']+=int((g&~info['local']&~rp).sum())
            if 'add_cap' in info:
                self.coverage['recoverable_fn_upper']+=int((g&~rp&scope&(info['raw']+info['add_cap']>0)).sum())
                self.coverage['droppable_fp_upper']+=int((~g&rp&scope&(info['raw']-info['drop_cap']<=0)).sum())
                self.coverage['recoverable_fn_with_raw_gate_upper']+=int((g&~rp&scope&raw_gate&(info['raw']+info['add_cap']>0)).sum())
                self.coverage['droppable_fp_with_raw_gate_upper']+=int((~g&rp&scope&raw_gate&(info['raw']-info['drop_cap']<=0)).sum())
            if info['counts'] is not None:
                prob=info['counts'].float().softmax(-1)
                exp=(prob*torch.arange(prob.shape[-1],device=prob.device)).sum(-1)
                active=scope.any(-1);self.count_sum+=float((exp-(scope&g).sum(-1)).abs()[active].sum());self.count_rows+=int(active.sum())
            if 'actions' in info and self.model.verifier.cfg.decision=='edit':
                for direction,score,target,mask in [('add',info['actions'][...,0],g,scope&~rp),('drop',info['actions'][...,1],~g,scope&rp)]:
                    pred=score.gt(0)&mask;truth=target&mask
                    self.action[direction+'_tp']+=int((pred&truth).sum());self.action[direction+'_pred']+=int(pred.sum());self.action[direction+'_gold']+=int(truth.sum())
        active=legal.any(-1);positive=g.any(-1)
        self.set_counts['rows']+=int(active.sum());self.set_counts['positive_rows']+=int(positive.sum())
        for tag,x in [('raw',rawpred),('pair_only',pairpred),('final',final)]:
            eq=((x==g)|~legal).all(-1)
            self.set_counts[tag+'_exact_all']+=int((eq&active).sum());self.set_counts[tag+'_exact_positive']+=int((eq&positive).sum())
            self.set_counts[tag+'_over']+=int(((x.sum(-1)>g.sum(-1))&active).sum())
            self.set_counts[tag+'_under']+=int(((x.sum(-1)<g.sum(-1))&active).sum())
        for i,doc in enumerate(data['doc_ids']):
            doc=int(doc);n=int(data['utterance_nums'][i])
            r=[tuple(x) for x in rawpred[i].nonzero().cpu().tolist()]
            p=[tuple(x) for x in pairpred[i].nonzero().cpu().tolist()]
            f=[tuple(x) for x in final[i].nonzero().cpu().tolist()]
            gg=data['pairs'][i,:int(data['pair_nums'][i])].cpu().tolist()
            self.raw.update((doc,*x) for x in r);self.pair_only.update((doc,*x) for x in p)
            for j in range(n):
                self.raw_emo[doc,j]=int(re[i,j]);self.raw_cause[doc,j]=int(rc[i,j]);self.final_cause[doc,j]=int(fc[i,j])
            self.doc_records.append(dict(doc=doc,gold=gg,raw=r,pair_only=p,final=f,
                raw_emo=re[i,:n].cpu().tolist(),raw_cause=rc[i,:n].cpu().tolist(),
                emotion=fe[i,:n].cpu().tolist(),cause=fc[i,:n].cpu().tolist(),
                gold_emo=data['labels'][i,:n].cpu().tolist(),gold_cause=data['cause_labels'][i,:n].cpu().tolist()))
    @torch.no_grad()
    def evaluate(self,loader,split,details=False):
        self.re_init();self.model.eval()
        for item in loader:
            if isinstance(item,tuple):
                p,data=item;p=move(p,self.config.device);data=move(data,self.config.device)
                _,out=self.model.forward_bundle(p,data)
            else:data=item;_,out=self.model(**data)
            self.add_output(data,out)
        t2=table2(self.preds,self.golds);t4,support=table4(self.typed_p,self.typed_g,self.config.label_dict)
        p=set(self.preds['ecp']);g=set(self.golds['ecp']);miss=g-p
        diag=dict(mask_fn=len(miss-self.legal_gold),classifier_fn=len((miss&self.legal_gold)-self.pre),gate_fn=len(miss&self.pre),pre_gate=score_pairs(self.pre,g))
        dist={}
        for k,fn in [('self',lambda d:d==0),('past1',lambda d:d==1),('past2_3',lambda d:2<=d<=3),('past4_6',lambda d:4<=d<=6),('past7plus',lambda d:d>=7),('past4plus',lambda d:d>=4),('future',lambda d:d<0)]:
            dist[k]=score_pairs({x for x in p if fn(x[1]-x[2])},{x for x in g if fn(x[1]-x[2])})
        cls={}
        for k in CATEGORIES:
            lid=self.config.label_dict[k];gg={x for x in g if self.gmap[x[:2]]==lid};hit=gg&p
            cls[k]=dict(gold=len(gg),relation_tp=len(hit),typed_tp=sum(self.emap[x[:2]]==lid for x in hit))
        def change(a,b):
            return dict(tp_added=len((b-a)&g),tp_lost=len((a-b)&g),fp_added=len((b-a)-g),fp_removed=len((a-b)-g))
        def fingerprint(pairs,emo,cause):
            return digest(dict(pairs=sorted(pairs),emotion=sorted((d,i,x) for (d,i),x in emo.items()),cause=sorted((d,i,x) for (d,i),x in cause.items())))
        result=dict(split=split,table2=t2,table4=t4,table4_gold_support=support,tail_macro=(t4['fear']+t4['disgust'])/2,
            pair_diagnostics=diag,distance=dist,class_diagnostics=cls,
            raw_same_model=score_pairs(self.raw,g),pair_only_same_model=score_pairs(self.pair_only,g),
            raw_to_final_changes=change(self.raw,p),raw_to_pair_changes=change(self.raw,self.pair_only),pair_to_final_changes=change(self.pair_only,p),
            prediction_sha256=fingerprint(p,self.emap,self.final_cause),
            raw_prediction_sha256=fingerprint(self.raw,self.raw_emo,self.raw_cause),
            pair_only_prediction_sha256=fingerprint(self.pair_only,self.raw_emo,self.raw_cause),
            coverage=dict(self.coverage),set_diagnostics=dict(self.set_counts),action_diagnostics=dict(self.action),
            count_mae=self.count_sum/self.count_rows if self.count_rows else None)
        result['emotion_utterance_classes']={}
        for k,i in self.config.label_dict.items():
            result['emotion_utterance_classes'][k]=score_pairs({x for x,y in self.emap.items() if y==i},{x for x,y in self.gmap.items() if y==i})
        if details:result['dialogues']=sorted(self.doc_records,key=lambda x:x['doc'])
        return result

@torch.no_grad()
def cache_batches(model,loader):
    model.eval();items=[];size=0
    keys=('labels','cause_labels','pairs','pair_nums','doc_ids','utterance_nums','speaker_ids')
    for data in loader:
        p,_=model.export(data)
        p=cpu(p);d=cpu({k:data[k] for k in keys})
        size+=sum(v.numel()*v.element_size() for v in p.values() if torch.is_tensor(v))
        items.append((p,d))
    print('CACHE READY',len(items),'batches',round(size/2**20,1),'MiB',flush=True)
    return items
