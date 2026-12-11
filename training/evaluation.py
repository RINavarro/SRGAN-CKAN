"""Fixed center-patch evaluation; continuous RGB and BT.601 limited-range Y."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from training.precision import autocast


def scores(a, b, scale, ms, metric):
    a, b = (a.float()+1)/2, (b.float()+1)/2
    delta = (a-b)[:, :, scale:-scale, scale:-scale]
    weights = delta.new_tensor([65.481, 128.553, 24.966]).view(1,3,1,1)/255
    def psnr(x): return float(-10*np.log10(max(x.square().mean().item(), 1e-12)))
    row = {'psnr_rgb': psnr(delta), 'psnr_y': psnr((delta*weights).sum(1))}
    if ms:
        from pytorch_msssim import ms_ssim
        row['ms_ssim_rgb'] = ms_ssim(a,b,data_range=1.).item()
    if metric is not None:
        row['lpips_rgb'] = metric(a*2-1,b*2-1).mean().item()
    return row


@torch.no_grad()
def evaluate(g, val, cfg, device, metric, sample=None):
    g.eval(); rows=[]; scale=cfg['model']['scale']
    for i,(lr,hr) in enumerate(DataLoader(val,batch_size=1)):
        lr,hr=lr.to(device),hr.to(device)
        with autocast(device,cfg['training']['precision']): sr=g(lr)
        sr=sr.float().clamp(-1,1)
        bic=F.interpolate(lr,size=hr.shape[-2:],mode='bicubic',align_corners=False).clamp(-1,1)
        row=scores(sr,hr,scale,cfg['evaluation']['ms_ssim'],metric)
        row.update({'bicubic_'+k:v for k,v in scores(bic,hr,scale,cfg['evaluation']['ms_ssim'],metric).items()})
        rows.append(row)
        if i==0 and sample is not None:
            nearest=F.interpolate(lr,size=hr.shape[-2:],mode='nearest')
            panel=torch.cat([nearest,bic,sr,hr],dim=3)[0]
            arr=((panel+1)*127.5).round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
            Image.fromarray(arr).save(sample)
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
