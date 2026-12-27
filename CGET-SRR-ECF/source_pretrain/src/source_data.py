"""Span-preserving WordPiece packing for source. ECF target uses original collator."""
import torch
from src.loader import build_mask
from torch.utils.data import DataLoader

def tokenize_doc(d,tok,cap=96):
    ids=[];maps=[];all_count=0
    for words in d['words']:
        pieces=[];mapping=[]
        for w in words:
            ts=tok.tokenize(w) or [tok.unk_token];p=len(pieces);pieces.extend(ts);mapping.append((p,len(pieces)))
        all_count+=len(pieces);pieces=pieces[:cap] or [tok.unk_token];ids.append(tok.convert_tokens_to_ids(pieces));maps.append(mapping)
    mapped=[];lost=[];partial=0
    for i,j,l,r in d['spans']:
        if j>i:continue
        a,b=maps[j][l][0],maps[j][r][1];limit=len(ids[j]);
        if a>=limit:lost.append([i,j]);continue
        partial+=int(b>limit);mapped.append([i,j,a,min(b,limit)])
    # Union of known intervals; completely lost span masks the corresponding pair.
    return dict(d,ids=ids,token_spans=mapped,lost_spans=lost,partial_spans=partial,wordpieces_total=all_count)

class SourceCollator:
    def __init__(self,cfg,tok):self.cfg=cfg;self.tok=tok
    def __call__(self,docs):
        B=len(docs);ns=[len(d['ids']) for d in docs];N=max(ns);L=max(len(x) for d in docs for x in d['ids']);seq=[];indices=[]
        y=torch.full((B,N),-100,dtype=torch.long);sp=torch.zeros(B,N,dtype=torch.long);known=torch.zeros(B,N,dtype=torch.bool);ck=known.clone();cause=torch.zeros(B,N,dtype=torch.long);sp_gold=torch.zeros(B,N,N,L,dtype=torch.bool);lost=torch.zeros(B,N,N,dtype=torch.bool);pairs=[];groups=[];gmask,smask,rmask=build_mask(ns,[d['speakers'] for d in docs]);cls=self.tok.cls_token_id;sep=self.tok.sep_token_id;pad=self.tok.pad_token_id
        for b,d in enumerate(docs):
            n=ns[b];q=[cls];idx=[]
            for x in d['ids']:
                if len(q)+len(x)+1>self.cfg.total_length:seq.append(q);q=[cls]
                start=len(q);q+=x+[sep];idx.append((len(seq),start,len(q)-1))
            seq.append(q);indices.append(idx);y[b,:n]=torch.tensor(d['labels']);sp[b,:n]=torch.tensor(d['speakers']);known[b,:n]=torch.tensor(d['known']);ck[b,:n]=torch.tensor(d['cause_known'])
            pairs.append(d['pairs']);groups.append((d['groups'],d['group_bad']))
            for i,j in d['pairs']:cause[b,j]=1
            for i,j,a,z in d['token_spans']:sp_gold[b,i,j,a:z]=True
            for i,j in d['lost_spans']:lost[b,i,j]=True
        mx=max(map(len,seq));K=max(map(len,pairs));p=torch.full((B,K,2),-100,dtype=torch.long)
        for b,x in enumerate(pairs):
            if x:p[b,:len(x)]=torch.tensor(x)
        result=dict(input_ids=torch.tensor([x+[pad]*(mx-len(x)) for x in seq]),input_masks=torch.tensor([[1]*len(x)+[0]*(mx-len(x)) for x in seq]),indices=indices,utterance_nums=torch.tensor(ns),speaker_ids=sp,labels=y,cause_labels=cause,pairs=p,pair_nums=torch.tensor(list(map(len,pairs))),gmasks=gmask,smasks=smask,rmasks=rmask,doc_ids=[d['id'] for d in docs],source_known=known,source_cause_known=ck,span_gold=sp_gold,span_lost=lost,group_data=groups)
        return {k:v.to(self.cfg.device) if torch.is_tensor(v) else v for k,v in result.items()}
