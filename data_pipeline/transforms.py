import random
import numpy as np
import torch

def patch(image, size, seed, training):
    w,h=image.size
    if min(w,h)<size:
        raise ValueError(f'Image smaller than patch: {image.size}')
    rng=random.Random(seed)
    x,y=(rng.randint(0,w-size),rng.randint(0,h-size)) if training else ((w-size)//2,(h-size)//2)
    return torch.from_numpy(np.array(image.crop((x,y,x+size,y+size)),copy=True)).permute(2,0,1).float()/127.5-1
