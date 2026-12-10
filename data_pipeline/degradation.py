import torch.nn.functional as F

def bicubic(hr, scale, antialias=True):
    return F.interpolate(hr.unsqueeze(0), scale_factor=1/scale, mode='bicubic',
                         align_corners=False, antialias=antialias).squeeze(0).clamp(-1,1)
