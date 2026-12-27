"""Original ECF reader, order, and corrected reproduction collator.
Shared corrected reproduction data protocol.
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.loader import read_data, build_dict, build_speaker_dict, SupervisedDataset, CollateFN
def make_loaders(cfg, tok, only=None):
    p=Path(cfg.dataset_dir)
    # The original speaker vocabulary uses all split metadata (not labels for
    # training). Preserve its order for exact checkpoint compatibility.
    data={s:read_data(str(p/(s+'.txt'))) for s in ('train','valid','test')}
    cfg.label_dict=data['label_dict']=build_dict(data['train'])
    cfg.speaker_dict=data['speaker_dict']=build_speaker_dict(data['train']+data['valid']+data['test'])
    required={'neutral':0,'surprise':1,'anger':2,'sadness':3,'joy':4,'disgust':5,'fear':6}
    if cfg.label_dict!=required: raise ValueError('ECF label dictionary mismatch: '+str(cfg.label_dict))
    cfg.emotion_counts=[sum(row['emotions'].count(name) for row in data['train']) for name,_ in sorted(cfg.label_dict.items(),key=lambda kv:kv[1])]
    idx=np.load(p/'video_id_mapping.npy',allow_pickle=True).item()
    for name,fn,dim in [('audio','audio_embedding_6373.npy',cfg.audio_dim),('video','video_embedding_4096.npy',cfg.video_dim)]:
        arr=np.load(p/fn,mmap_mode='r')
        if arr.ndim!=2 or arr.shape[1]!=dim: raise ValueError(str((fn,arr.shape,dim)))
        data[name]={(int(k.split('utt')[0][3:]),int(k.split('utt')[1])):arr[v] for k,v in idx.items()}
    coll=CollateFN(tok,cfg,data['video'],data['audio'])
    loaders={s:DataLoader(SupervisedDataset(data,s),batch_size=cfg.batch_size,shuffle=s=='train',collate_fn=coll,num_workers=0,
                generator=torch.Generator().manual_seed(cfg.seed) if s=='train' else None) for s in (only or ('train','valid','test'))}
    return loaders
