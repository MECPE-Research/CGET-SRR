import fixture
import torch
from src.network import HiLoCETL,make_model,masked_ce
from src.model import TextClassification
from src.presets import PRESETS,SOURCES,VARIANTS
from src.evidence import span_loss,token_tensor
from src.source_data import tokenize_doc,SourceCollator
from src.corpus import parse,group_indices
from run_experiment import MODS,optimizer,evaluate,compare,transfer_keys
from src.diagnostics import source_gradient_diagnostics

def main():
    torch.set_num_threads(1);n=0;d=fixture.batch();valid=torch.arange(8)[None]<d['utterance_nums'][:,None];legal=valid[:,:,None]&valid[:,None,:]&torch.ones(8,8,dtype=torch.bool).tril()
    for m in MODS:
        for v in VARIANTS:
            torch.manual_seed(0xC0DE);cfg=fixture.config(m);model=make_model(cfg,None,v,24)
            if m=='all' and v=='hilo_base':
                ref=TextClassification(cfg,None).eval();ref.load_state_dict(model.state_dict(),strict=True);model.eval()
                with torch.no_grad():
                    l0,o0=ref(**d);l,o,_=model(**d);assert torch.allclose(l,l0,atol=1e-6) and all(torch.equal(a,b) for a,b in zip(o,o0)),(l,l0)
            opt=optimizer(model,cfg);model.train()
            for step in range(2):
                opt.zero_grad();l,o,_=model(**d);assert torch.isfinite(l);l.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),1));opt.step()
            model.eval()
            with torch.no_grad():
                _,out,_=model(**d);changed=dict(d,labels=torch.where(valid,(d['labels']+2)%7,d['labels']),cause_labels=1-d['cause_labels'],pair_nums=torch.zeros_like(d['pair_nums']))
                if m not in ('text_audio','all'):changed['audio_features']=torch.randn_like(d['audio_features'])*100
                if m not in ('text_video','all'):changed['video_features']=torch.randn_like(d['video_features'])*100
                _,out2,_=model(**changed);assert all(torch.equal(x,y) for x,y in zip(out,out2)),(m,v,'label/AV leakage');assert torch.equal(out[-1],legal)
            r=evaluate(model,[d],cfg,'valid');other=make_model(cfg,None,v,24);other.load_state_dict(model.state_dict(),strict=True);compare(r,evaluate(other,[d],cfg,'valid'));n+=1
    print('PASS',n,'target variant/modality forward-backward, native all parity, no gold/modal leakage, strict reload')
    raw=dict(id=1,lines=['normal','longword trigger','emotion'],words=[['normal'],['longword','trigger'],['emotion']],labels=[0,0,4],speakers=[0,1,0],pairs=[[2,0],[2,1]],known=[True,True,True],cause_known=[True]*3,spans=[[2,0,0,0],[2,1,1,1]],groups=[[2,[0,1]]],group_bad=[])
    tok=fixture.Tok();x=tokenize_doc(raw,tok,96);assert x['token_spans']==[[2,0,0,2],[2,1,2,4]];cut=tokenize_doc(raw,tok,2);assert cut['lost_spans']==[[2,1]]
    cfg=fixture.config('text');b=SourceCollator(cfg,tok)([x,cut]);assert b['span_gold'].sum()==6 and b['span_lost'].sum()==1
    for name,opts in SOURCES.items():
        torch.manual_seed(0xC0DE);m=HiLoCETL(cfg,tok,'hilo_stable',24,source=opts);m.train();opt=optimizer(m,cfg)
        for step in range(2):
            opt.zero_grad();l,out,_=m(source_step=step,source_total=6,probe=True,**b)
            assert torch.isfinite(l)
            if opts.get('decouple'):
                dprobe=source_gradient_diagnostics(m)
                assert dprobe['span_grad_implicit_q']==0 and dprobe['span_grad_implicit_k']==0
                assert dprobe['span_grad_shared_h']>0 and dprobe['span_grad_shared_token']>0
                # At initialization bridge is zero; by step two the task can train Q/K.
                if step:assert dprobe['task_grad_implicit_q']>0 and dprobe['task_grad_implicit_k']>0
                task=m.span_head.query[0].weight
                assert m.span_head.query[0].weight.data_ptr()!=m.evidence.query[0].weight.data_ptr()
            l.backward();assert m.bert.emb.weight.grad.abs().sum()>0;opt.step()
            if opts.get('span'):
                head=m.span_head if opts.get('decouple') else m.evidence
                assert head.query[0].weight.grad.abs().sum()>0
        assert m.speaker_embedder.weight.grad is None and all(p.grad is None for p in m.audio_linear.parameters()) and all(p.grad is None for p in m.video_linear.parameters())
        assert torch.isfinite(l)
        assert not any(k.startswith(('speaker_embedder.','audio_linear.','video_linear.','span_head.')) for k in transfer_keys(m.state_dict(),'full',opts.get('retain',False)))
    # Shared native and implicit parameters have identical initialization across
    # Capacity/Coupled/Decoupled. Separate span head never changes inference.
    torch.manual_seed(0xC0DE);cap=HiLoCETL(cfg,tok,'hilo_stable',24,source=SOURCES['evidence_capacity']).eval()
    torch.manual_seed(0xC0DE);dec=HiLoCETL(cfg,tok,'hilo_stable',24,source=SOURCES['decoupled']).eval()
    assert all(torch.equal(x,dec.state_dict()[k]) for k,x in cap.state_dict().items())
    with torch.no_grad():
        _,o1,_=cap(**b);_,o2,_=dec(**b)
        assert all(torch.equal(x,y) for x,y in zip(o1,o2))
        # Perturb every explicit parameter, change gold spans: no prediction change.
        for p in dec.span_head.parameters():p.add_(torch.randn_like(p))
        _,o3,_=dec(**dict(b,span_gold=~b['span_gold']))
        assert all(torch.equal(x,y) for x,y in zip(o2,o3))
    print('PASS source initialization parity, explicit head perturbation and gold-span inference isolation, shared gradient and separate Q/K checks')
    # Completely unknown emotional row and completely lost span are not penalized.
    scores=torch.randn(1,2,2,3,requires_grad=True);tm=torch.ones(1,2,3,dtype=torch.bool);legal=torch.ones(1,2,2,dtype=torch.bool).tril();known=torch.tensor([[True,False]]);gold=torch.zeros(1,2,2,dtype=torch.long);sg=torch.zeros_like(scores,dtype=torch.bool);lost=torch.zeros_like(gold,dtype=torch.bool)
    l,_=span_loss(scores,tm,legal,known,gold,sg,lost);l.backward();assert not scores.grad[:,1].any();assert torch.isfinite(masked_ce(torch.randn(1,2,2),torch.zeros(1,2,dtype=torch.long),torch.zeros(1,2,dtype=torch.bool)))
    print('PASS',len(SOURCES),'source objectives; wordpiece and truncation mapping; span unknown masking; no fake AV/speaker training; transfer prefixes')
if __name__=='__main__':main()
