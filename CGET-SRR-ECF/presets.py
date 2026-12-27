"""Each named preset can be independently trained from original local BERT."""
BASE=dict(query_mode='natural',query_dim=192,temporal=True,query_residual=True,query_cap=.5,
          word_attention=True,modality_attention=True,directional=True,contrast_weight=.05,emotion_contrast_weight=.02,
          consistency_weight=0.,contrast_start=2,contrast_ramp=3,tau=.15,inter_contrast=False)
PRESETS={
 'base':dict(query_mode='off',contrast_weight=0.,emotion_contrast_weight=0.),
 'qdcm':{},
 'q_only':dict(contrast_weight=0.,emotion_contrast_weight=0.),
 'q_relation':dict(emotion_contrast_weight=0.),
 'q_nodirection':dict(directional=False),
 'q_shared':dict(query_mode='shared'),
 'q_learned':dict(query_mode='learned'),
 'q_noresidual':dict(query_residual=False),
 'q_notemporal':dict(temporal=False),
 'q_cls':dict(word_attention=False),
 'q_uniformmodal':dict(modality_attention=False),
 'q_lowcontrast':dict(contrast_weight=.02,emotion_contrast_weight=.01),
 'q_tail':dict(emotion_contrast_weight=.05),
 'q_inter':dict(inter_contrast=True),
 'q_consistent':dict(consistency_weight=.02),
 'q_cap1':dict(query_cap=1.),
 'q_early':dict(contrast_start=0),
}
SCREEN=['base','qdcm','q_only','q_relation','q_nodirection','q_shared','q_learned','q_notemporal']

def get(name): return {**BASE,**PRESETS[name]}

# NT2: same backbone and original optimizer/decoder, only independent query mechanisms.
# Existing BASE and old presets are intentionally not modified (legacy checkpoint replay).
PRESETS.update({
    'q_nt_uniform': dict(temporal=False, modality_attention=False),
    'q_nt_nocl': dict(temporal=False, contrast_weight=0., emotion_contrast_weight=0.),
    'q_nt_learned': dict(temporal=False, query_mode='learned'),
    'q_nt_text': dict(temporal=False, evidence_mode='text'),
    'q_nt_normuniform': dict(temporal=False, evidence_mode='norm_uniform'),
    'q_nt_cos': dict(temporal=False, evidence_mode='cosine'),
    'q_nt_anchor': dict(temporal=False, evidence_mode='anchor'),
    'q_nt_viewcl': dict(temporal=False, contrast_view=True),
    'q_nt_cross': dict(temporal=False, cross_mix=.35),
    'q_nt_causecap': dict(temporal=False, cause_scale=.5),
    'q_nt_v2': dict(temporal=False, evidence_mode='anchor', contrast_view=True, cross_mix=.35, cause_scale=.75),
})
