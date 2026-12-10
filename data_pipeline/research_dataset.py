from pathlib import Path
import hashlib
import struct
from PIL import Image
from torch.utils.data import Dataset
from data_pipeline.transforms import patch
from data_pipeline.degradation import bicubic


def audit(root, size):
    result={}
    seen={}
    for split in ('train','validation'):
        paths=sorted(p for p in (Path(root)/split/'hr').rglob('*') if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'))
        if not paths: raise ValueError(f'Empty split: {split}')
        records=[]
        for p in paths:
            with Image.open(p) as im:
                im=im.convert('RGB')
                if min(im.size)<size: raise ValueError(f'Image too small: {p}')
                digest=hashlib.sha256(struct.pack('>II',*im.size)+im.tobytes()).hexdigest()
            if digest in seen: raise ValueError(f'Duplicate RGB image: {p} and {seen[digest]}')
            seen[digest]=p
            records.append({'path':str(p.resolve()),'rgb_sha256':digest})
        result[split]=records
    return result


class ResearchDataset(Dataset):
    def __init__(self, records, cfg, training):
        self.records=records
        self.size=cfg['data']['hr_size']; self.scale=cfg['model']['scale']
        self.antialias=cfg['data']['antialias']; self.seed=cfg['experiment']['seed']
        self.training=training; self.epoch=0
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        with Image.open(self.records[i]['path']) as im:
            hr=patch(im.convert('RGB'),self.size,self.seed+self.epoch*len(self)+i,self.training)
        return bicubic(hr,self.scale,self.antialias),hr
