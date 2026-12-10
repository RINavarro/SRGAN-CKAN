import argparse, json, random, time, subprocess
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from configuration import load_config, build_generator
from data_pipeline.research_dataset import audit, ResearchDataset
from training import pretrain, adversarial
from training.precision import autocast


def run(cfg, audit_only=False):
    manifest=audit(cfg['data']['root'],cfg['data']['hr_size'])
    print('Independent exact RGB images:', {k:len(v) for k,v in manifest.items()},flush=True)
    if audit_only: return
    seed=cfg['experiment']['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); t=cfg['training']
    if t['precision']=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()): raise RuntimeError('CUDA BF16 required')
    if cfg['evaluation']['ms_ssim'] and cfg['data']['hr_size']<=160: raise ValueError('Default MS-SSIM requires HR >160')
    torch.backends.cudnn.benchmark=False
    name=cfg['experiment']['name']; out=Path(cfg['output_root'])/f'{name}_{time.time_ns()}'
    out.mkdir(parents=True,exist_ok=False)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'environment.json').write_text(json.dumps({'torch':str(torch.__version__),'cuda':torch.version.cuda,'device':str(device),'git':subprocess.getoutput('git rev-parse HEAD'),'git_status':subprocess.getoutput('git status --short')},indent=2))
    train=ResearchDataset(manifest['train'][:cfg['data']['train_limit'] or None],cfg,True)
    val=ResearchDataset(manifest['validation'][:cfg['data']['validation_limit'] or None],cfg,False)
    g=build_generator(cfg).to(device)
    print('Generator parameters:',sum(p.numel() for p in g.parameters()),flush=True)
    opt=torch.optim.Adam(g.parameters(),lr=t['pretrain_lr'])
    metric=None
    if cfg['evaluation']['lpips']:
        import lpips
        metric=lpips.LPIPS(net='alex').eval().requires_grad_(False).to(device)
    def sync():
        if device.type=='cuda': torch.cuda.synchronize()
    def evaluate():
        g.eval(); rows=[]
        with torch.no_grad():
            for lr,hr in DataLoader(val,batch_size=1):
                lr,hr=lr.to(device),hr.to(device)
                with autocast(device,t['precision']): sr=g(lr)
                sr=sr.float().clamp(-1,1); a=(sr+1)/2; b=(hr+1)/2
                # RGB PSNR, fixed border shave of scale pixels.
                s=cfg['model']['scale']; mse=(a[:,:,s:-s,s:-s]-b[:,:,s:-s,s:-s]).square().mean().item()
                row={'psnr_rgb':-10*np.log10(max(mse,1e-12))}
                if cfg['evaluation']['ms_ssim']:
                    from pytorch_msssim import ms_ssim
                    row['ms_ssim_rgb']=ms_ssim(a,b,data_range=1.).item()
                if metric is not None: row['lpips_rgb']=metric(sr,hr).mean().item()
                rows.append(row)
        return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    d=vgg=do=None
    for phase,epochs in [('pretrain',t['pretrain_epochs']),('adversarial',t['adversarial_epochs'])]:
        if not epochs: continue
        if phase=='adversarial':
            from models.Discriminator import Discriminator
            from models.VGGFeatureExtractor import VGGFeatureExtractor
            d=Discriminator(norm='none',operator='cnn').to(device)
            vgg=VGGFeatureExtractor().eval().to(device)
            opt=torch.optim.Adam(g.parameters(),lr=t['generator_lr']); do=torch.optim.Adam(d.parameters(),lr=t['discriminator_lr'])
        for epoch in range(epochs):
            g.train(); train.epoch=epoch+(t['pretrain_epochs'] if phase=='adversarial' else 0)
            loader=DataLoader(train,batch_size=t['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed+train.epoch))
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
            sync(); start=time.perf_counter(); losses=[]
            for lr,hr in loader:
                lr,hr=lr.to(device),hr.to(device)
                row=pretrain.step(g,opt,lr,hr,t['precision']) if phase=='pretrain' else adversarial.step(g,d,vgg,opt,do,lr,hr,t)
                if not all(np.isfinite(v) for v in row.values()): raise FloatingPointError(row)
                losses.append(row)
            sync(); elapsed=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None
            row={'phase':phase,'epoch':epoch+1,'train_seconds':elapsed,'peak_allocated_mib':peak,**{k:float(np.mean([r[k] for r in losses])) for k in losses[0]},**evaluate()}
            print(row,flush=True)
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
            state={'generator':g.state_dict(),'optimizer':opt.state_dict(),'config':cfg,'phase':phase,'epoch':epoch+1,'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
            if d is not None: state.update(discriminator=d.state_dict(),discriminator_optimizer=do.state_dict())
            tmp=out/'latest.tmp'; torch.save(state,tmp); tmp.replace(out/'latest.pt')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--audit-only',action='store_true'); args=p.parse_args(); run(load_config(args.config),args.audit_only)
