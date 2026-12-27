#!/usr/bin/env python
"""Small real-environment probe; never reads dataset or checkpoints."""
import argparse, io, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.layer import WeightDrop

p=argparse.ArgumentParser()
p.add_argument('--device',default='cpu')
p.add_argument('--expect-fixed',action='store_true')
p.add_argument('--simulate-legacy-cache',action='store_true',
               help='Testing on modern torch only; emulate pre-refresh RNN cache')
a=p.parse_args()
if a.simulate_legacy_cache:
    if hasattr(torch.nn.modules.rnn.RNNBase,'_update_flat_weights'):
        torch.nn.modules.rnn.RNNBase._update_flat_weights=lambda self:None
torch.manual_seed(73)
torch.backends.cudnn.enabled=False
device=torch.device(a.device)
def make():
    return WeightDrop(torch.nn.LSTM(5,7,batch_first=True,bidirectional=True),
                      ['weight_hh_l0'],dropout=.1).to(device)

m=make()
opt=torch.optim.SGD(m.parameters(),lr=.1)
x=torch.randn(2,6,5,device=device)
report={'torch':str(torch.__version__),'device':str(device),
        'legacy_cache_sim':a.simulate_legacy_cache,'directions':{}}
m.train()
before={name:getattr(m,name+'_raw').detach().clone() for name in m.weights}
y=m(x,None)[0]
for name in m.weights:
    idx=m.module._flat_weights_names.index(name)
    report['directions'][name]={'cache_is_current':m.module._flat_weights[idx] is getattr(m.module,name),
         'duplicate_registered':name in m.module._parameters}
y.square().mean().backward()
for name in m.weights:
    g=getattr(m,name+'_raw').grad
    report['directions'][name]['raw_grad_norm']=None if g is None else float(g.norm())
opt.step()
for name in m.weights:
    report['directions'][name]['raw_change_max']=float((getattr(m,name+'_raw').detach()-before[name]).abs().max())
m.eval()
with torch.no_grad():
    old=m(x,None)[0].clone()
    buf=io.BytesIO()
    torch.save(m.state_dict(),buf)
    buf.seek(0)
    state=torch.load(buf,map_location='cpu')
    n=make();n.load_state_dict(state,strict=True);n.eval()
    re=n(x,None)[0]
    report['replay_max_abs']=float((old-re).abs().max())
    report['replay_allclose']=bool(torch.allclose(old,re,rtol=1e-5,atol=1e-6))
print(json.dumps(report,indent=2))
if a.expect_fixed:
    assert all(d['cache_is_current'] and not d['duplicate_registered'] and
               d['raw_grad_norm'] is not None and d['raw_grad_norm']>0 and d['raw_change_max']>0
               for d in report['directions'].values()),'WeightDrop gradient/cache failure'
    assert report['replay_allclose'],'WeightDrop replay failed'
    print('WEIGHTDROP PROBE PASS')
