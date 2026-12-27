"""CETL-v2: fixed four-way controls and decoupled source objectives.
All targets use the same corrected HiLo evaluator and Stable path, except native baseline.
"""
from collections import OrderedDict
SOURCES={
    'pair':{}, 'span':dict(span=True),
    'evidence_capacity':dict(retain=True),
    'evidence':dict(span=True,retain=True),
    'decoupled':dict(span=True,retain=True,decouple=True,span_weight=.5),
    'decoupled_soft':dict(span=True,retain=True,decouple=True,span_weight=.15),
    'decoupled_pair_only':dict(span=True,retain=True,decouple=True,span_weight=0.),
    'shared_soft':dict(span=True,retain=True,decouple=False,span_weight=.15),
}
LEGACY_SOURCES=('pair','span','evidence_capacity','evidence')
NEW_SOURCES=('decoupled','decoupled_soft')
PRESETS=OrderedDict()
def add(v,source=None,parent='hilo_stable',stage='reference',**kwargs):
    PRESETS[v]=dict(source=source,transfer='encoder',parent=parent,stage=stage,**kwargs)
add('hilo_base',parent=None,stage='baseline',native=True)
add('hilo_stable',parent='hilo_base',stage='baseline')
add('cetl_pair_encoder','pair')
add('cetl_span_encoder','span','cetl_pair_encoder')
add('cetl_evidence_capacity','evidence_capacity','cetl_pair_encoder',retain=True)
add('cetl_evidence','evidence','cetl_evidence_capacity',retain=True)
# Same fresh implicit architecture and seed; different knowledge in the backbone.
add('pair_fresh','pair','cetl_pair_encoder',retain=True,fresh=True)
add('span_fresh','span','pair_fresh',stage='fusion',retain=True,fresh=True)
# Source-trained implicit selector either kept, reset, or removed.
add('decoupled_encoder','decoupled','cetl_span_encoder')
add('decoupled','decoupled','cetl_evidence_capacity',stage='fusion',retain=True)
add('decoupled_reset','decoupled','decoupled',stage='fusion',retain=True,fresh=True)
add('decoupled_soft_encoder','decoupled_soft','decoupled_encoder')
add('decoupled_soft','decoupled_soft','decoupled',stage='fusion',retain=True)
VARIANTS=tuple(PRESETS)
CORE=tuple(v for v in VARIANTS if v not in ('decoupled_reset','decoupled_soft_encoder'))
ANCHORS=('hilo_base','hilo_stable','cetl_span_encoder','cetl_evidence_capacity')
FACTORIALS={
    'fresh_evidence':(('span_knowledge','fresh_implicit'),{(0,0):'cetl_pair_encoder',(1,0):'cetl_span_encoder',(0,1):'pair_fresh',(1,1):'span_fresh'}),
}
