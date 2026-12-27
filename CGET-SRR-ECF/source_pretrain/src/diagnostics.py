"""Sampled gradient diagnostics. Extra autograd only on selected batches."""
import torch
import torch.nn.functional as F
from collections import defaultdict

def task_cosines(probe):
    if probe is None:return {}
    h,*losses=probe;gs=[]
    for loss in losses:
        g=torch.autograd.grad(loss,h,retain_graph=True,allow_unused=True)[0]
        gs.append(torch.zeros_like(h).reshape(-1) if g is None else g.detach().reshape(-1))
    return {f'cos_{a}_{b}':float(F.cosine_similarity(gs[i],gs[j],dim=0)) for i,j,a,b in [(0,1,'emotion','cause'),(0,2,'emotion','pair'),(1,2,'cause','pair')]}

def grad_groups(model):
    groups=defaultdict(list)
    for name,p in model.named_parameters():
        if p.grad is not None:
            key=name.split('.')[0];groups[key if key in ('bert','emotion_linear','cause_linear','biaffine','rope_embedder','evidence','group') else 'other_native'].append(p.grad.detach().norm())
    return {k:float(torch.stack(v).norm()) for k,v in groups.items()}

def source_gradient_diagnostics(model):
    """Sample separate objectives before their joint backward.
    Decoupled arms must have no direct span gradient on implicit Q/K.
    The shared arm is expected to receive both objectives on the same Q/K.
    All three keep shared encoder gradients and matched source training steps.
    """
    p=model.source_probe
    if p is None:return {}
    h,token,task,span=p
    params=(h,token,model.evidence.query[0].weight,model.evidence.key[0].weight)
    a=torch.autograd.grad(task,params,retain_graph=True,allow_unused=True)
    b=torch.autograd.grad(span,params,retain_graph=True,allow_unused=True)
    def norm(g):return float(g.detach().norm()) if g is not None else 0.
    out={'source_gradient_probe_n':1.}
    for i,name in enumerate(('shared_h','shared_token','implicit_q','implicit_k')):
        an,bn=norm(a[i]),norm(b[i])
        out['task_grad_'+name]=an;out['span_grad_'+name]=bn
        defined=an>0. and bn>0.
        out['task_span_cos_n_'+name]=float(defined)
        cos=float(F.cosine_similarity(a[i].detach().reshape(-1),b[i].detach().reshape(-1),dim=0)) if defined else 0.
        out['task_span_cos_'+name]=cos
        out['task_span_conflict_n_'+name]=float(defined and cos<0.)
    decoupled=bool(model.source.get('decouple'))
    if decoupled and (b[2] is not None or b[3] is not None):
        raise RuntimeError('Explicit span loss leaked into decoupled implicit Q/K')
    if not decoupled and (b[2] is None or b[3] is None):
        raise RuntimeError('Shared evidence head does not receive span objective')
    bert_matrix=[x for n,x in model.named_parameters()
                 if n.startswith('bert.') and x.requires_grad and x.ndim>=2]
    transfer=bert_matrix[-1:]+[x for n,x in model.named_parameters()
                 if n.startswith('fusion.') and x.requires_grad]
    grads=torch.autograd.grad(span,transfer,retain_graph=True,allow_unused=True)
    norms=[norm(g) for g in grads if g is not None]
    out['span_grad_transferred_params_max']=max(norms,default=0.)
    if float(model.source.get('span_weight',.5))==0. and any(x!=0. for x in norms):
        raise RuntimeError('Pair-only source has nonzero span gradient')
    model.source_probe=None
    return out
