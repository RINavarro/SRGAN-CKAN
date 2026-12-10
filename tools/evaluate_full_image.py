"""Inferencia CKAN x4 sobre imagen completa, con halo y prueba de equivalencia."""
import argparse
import csv
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from train_ckan_exploratory import build_model


def save_image(x, path):
    a = ((x[0].float().cpu().clamp(-1, 1)+1)*127.5).round().byte()
    Image.fromarray(a.permute(1,2,0).numpy()).save(path)


def infer(model, lr, tile, halo):
    h,w = lr.shape[-2:]
    out = torch.empty((1,3,h*4,w*4), dtype=torch.float32)
    for y in range(0,h,tile):
        for x in range(0,w,tile):
            b,r = min(y+tile,h),min(x+tile,w)
            y0,x0 = max(0,y-halo),max(0,x-halo)
            y1,x1 = min(h,b+halo),min(w,r+halo)
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                z = model(lr[:,:,y0:y1,x0:x1].cuda()).float().cpu()
            if not torch.isfinite(z).all():
                raise RuntimeError('Salida no finita')
            out[:,:,4*y:4*b,4*x:4*r] = z[:,:,4*(y-y0):4*(b-y0),4*(x-x0):4*(r-x0)]
        print(f'  Filas LR: {b}/{h}',flush=True)
    return out


def compare(model, lr, halo):
    # Dos fronteras internas y bordes reales; mismo tensor para ambos métodos.
    patch = lr[:,:,:96,:96].contiguous()
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        direct = model(patch.cuda()).float().cpu()
    tiled = infer(model,patch,48,halo)
    d = (direct-tiled).abs()/2
    return d.max().item(),d.mean().item(),d.square().mean().sqrt().item()


def montage(items, path):
    width=480
    thumbs=[]
    for label,p in items:
        im=Image.open(p).convert('RGB')
        im=im.resize((width,round(im.height*width/im.width)),Image.Resampling.NEAREST if label=='LR' else Image.Resampling.LANCZOS)
        thumbs.append((label,im))
    canvas=Image.new('RGB',(len(items)*(width+12)+12,max(im.height for _,im in thumbs)+52),'white')
    draw=ImageDraw.Draw(canvas)
    try: font=ImageFont.truetype('/usr/share/fonts/gsfonts/NimbusSans-Regular.otf',22)
    except OSError: font=ImageFont.load_default()
    for i,(label,im) in enumerate(thumbs):
        x=12+i*(width+12)
        draw.text((x+width//2,18),label,fill='black',font=font,anchor='mt')
        canvas.paste(im,(x,40))
    canvas.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,default=Path('dataset/validation/hr/0002.png'))
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--steps',type=int,nargs='+',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--tile',type=int,default=128)
    p.add_argument('--halo',type=int,default=32)
    p.add_argument('--max-diff',type=float,default=0.005)
    p.add_argument('--mean-diff',type=float,default=0.0005)
    a=p.parse_args()
    if a.tile<1 or a.halo<16 or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error('Se requiere CUDA BF16, tile positivo y halo >=16')
    for step in a.steps:
        if not (a.run_dir/'checkpoints'/f'step_{step:06d}.pt').is_file():
            p.error(f'Checkpoint ausente: {step}')
    with Image.open(a.image) as im:
        arr=np.asarray(im.convert('RGB')).copy()
    h,w=arr.shape[:2]
    if h%4 or w%4: p.error('Dimensiones HR deben ser divisibles entre 4')
    hr=torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).float().div(255).mul(2).sub(1)
    lr=F.interpolate(hr,size=(h//4,w//4),mode='bicubic',align_corners=False).clamp(-1,1)
    bic=F.interpolate(lr,size=(h,w),mode='bicubic',align_corners=False).clamp(-1,1)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    for name,t in [('lr',lr),('hr',hr),('bicubic',bic)]: save_image(t,a.output_dir/f'{name}.png')
    items=[('LR',a.output_dir/'lr.png'),('Bicubica',a.output_dir/'bicubic.png')]
    def metrics(label,pred,**extra):
        e=(pred.double()-hr.double())/2
        mse=e.square().mean().item()
        return dict(model=label,psnr_rgb=-10*math.log10(mse) if mse else math.inf,mse_rgb=mse,**extra)
    rows=[metrics('bicubic',bic,max_diff='',mean_diff='',rmse_diff='',seconds='',peak_mib='')]
    for step in a.steps:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            state=torch.load(a.run_dir/'checkpoints'/f'step_{step:06d}.pt',map_location='cpu',weights_only=True)
        cfg=state['config']
        if state['step']!=step or cfg['scale']!=4 or cfg['blocks']!=4: raise RuntimeError('Checkpoint incompatible')
        model=build_model(SimpleNamespace(**cfg)).cuda().eval()
        model.load_state_dict(state['model'],strict=True)
        del state
        mx,mean,rmse=compare(model,lr,a.halo)
        print(f'Paso {step}: equivalencia max={mx:.7g}, mean={mean:.7g}, rmse={rmse:.7g}',flush=True)
        if mx>a.max_diff or mean>a.mean_diff:
            raise RuntimeError('Equivalencia fuera de tolerancia; revisar antes de inferencia completa')
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        pred=infer(model,lr,a.tile,a.halo)
        torch.cuda.synchronize()
        row=metrics(f'CKAN {step}',pred,max_diff=mx,mean_diff=mean,rmse_diff=rmse,seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        path=a.output_dir/f'sr_step_{step:06d}.png'
        save_image(pred,path); items.append((f'CKAN {step}',path)); rows.append(row)
        print(row,flush=True)
        with (a.output_dir/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        del model,pred
        montage(items+[('HR',a.output_dir/'hr.png')],a.output_dir/'comparison.png')

if __name__=='__main__': main()
