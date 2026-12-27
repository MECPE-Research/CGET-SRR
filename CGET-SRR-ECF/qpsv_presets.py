"""Fixed hypotheses. Every option below is declared before Test."""
from dataclasses import dataclass,replace,asdict
from presets import get as mother_get
MODS=('text','text_audio','text_video','all')
MOTHERS={'cos':'q_nt_cos','cap':'q_nt_causecap'}
@dataclass(frozen=True)
class Spec:
    mode:str='frozen'       # reference / frozen / naive / joint / endpoint
    evidence:str='query'   # query / shared / scalar
    retrieval:bool=True
    decision:str='edit'    # edit / direct / calibrate
    peers:str='split'      # split / all / none
    count:bool=False
    remote:int=0
    window:int=6
    dim:int=96
    dropout:float=.1
    cap_add:float=1.8
    cap_drop:float=1.3
    guard:float=.50
    balance:float=.5
    row_mix:float=.25
    rank:float=0.
    count_mix:float=.15
    endpoint:str='off'     # off / e / c / both / fine
    tail_mix:float=0.
    parent:str=''
    lr:float=3e-4
    joint_weight:float=.10
    naive_count:bool=False
    detach_verifier:bool=False
    select:str='pair'
    strict_pairwise:bool=False
    pair_evidence_dim:int=0
    shared_pair_evidence:bool=False
S=Spec()
PRESETS={
 'base':replace(S,mode='reference'),
 'naive_set':replace(S,mode='naive'),
 'naive_count':replace(S,mode='naive',naive_count=True),
 'frozen_lsv_set':replace(S,mode='legacy'),
 'frozen_lsv_count':replace(S,mode='legacy',naive_count=True),
 'cal':replace(S,evidence='scalar',decision='calibrate',peers='none'),
 'shared':replace(S,evidence='shared',retrieval=False,decision='direct',peers='all'),
 'query_noret':replace(S,retrieval=False,decision='direct',peers='all'),
 'query':replace(S,decision='direct',peers='all'),
 'edit_noset':replace(S,peers='none'),
 'edit_peer':replace(S,peers='all'),
 'edit':S,
 'edit_recover':replace(S,cap_drop=0.),
 'edit_reject':replace(S,cap_add=0.),
 'edit_count':replace(S,count=True),
 'edit_remote':replace(S,remote=2),
 'edit_count_remote':replace(S,count=True,remote=2),
 'edit_rank':replace(S,rank=.15),
 'edit_wide':replace(S,cap_add=3.0,cap_drop=2.0,guard=.25),
 'edit_unweighted':replace(S,balance=0.),
 'joint_edit':replace(S,mode='joint'),
 'joint_detach':replace(S,mode='joint',detach_verifier=True),
 'endpoint_e':replace(S,mode='endpoint',endpoint='e',parent='edit'),
 'endpoint_c':replace(S,mode='endpoint',endpoint='c',parent='edit'),
 'endpoint_fine':replace(S,mode='endpoint',endpoint='fine',parent='edit'),
 'endpoint_both':replace(S,mode='endpoint',endpoint='both',parent='edit'),
 'endpoint_guard':replace(S,mode='endpoint',endpoint='both',parent='edit',select='guarded'),
 'endpoint_tail':replace(S,mode='endpoint',endpoint='fine',parent='edit',tail_mix=.20),
 'endpoint_count_remote':replace(S,mode='endpoint',endpoint='both',parent='edit_count_remote',count=True,remote=2),
}
SCREEN=[v for v,p in PRESETS.items() if p.mode!='endpoint']
ENDPOINTS=[v for v,p in PRESETS.items() if p.mode=='endpoint']
CORE=['base','cal','shared','query_noret','query','edit_noset','edit','edit_count','edit_remote','edit_count_remote','endpoint_both','naive_set','joint_edit']
def expand(name):
    return {'screen':SCREEN,'endpoints':ENDPOINTS,'full':list(PRESETS),'core':CORE}.get(name,name.split(','))
def mother_settings(family,modality,seed,epochs=20):
    v=MOTHERS[family]
    return dict(mother_get(v),variant=v,modality=modality,seed=seed,epochs=epochs,selection='pair',padding_mode='corrected')
