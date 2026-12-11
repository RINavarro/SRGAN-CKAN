import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from configuration import load_config, build_generator
from data_pipeline.research_dataset import audit, ResearchDataset
from training import pretrain, adversarial
from training.evaluation import evaluate
from training.experiment import (fingerprint, dataset_fingerprint, provenance,
                                 atomic_save, restore_rng, write_reports)


def run(cfg, audit_only=False, resume=None, stop_after=None):
    manifest=audit(cfg['data']['root'],cfg['data']['hr_size'])
    print('Independent exact RGB images:', {k:len(v) for k,v in manifest.items()},flush=True)
    if audit_only: return
    seed=cfg['experiment']['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); t=cfg['training']
    if t['precision']=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()): raise RuntimeError('CUDA BF16 required')
    if cfg['evaluation']['ms_ssim'] and cfg['data']['hr_size']<=160: raise ValueError('Default MS-SSIM requires HR >160')
    if min(t['pretrain_epochs'],t['adversarial_epochs'])<0 or not t['pretrain_epochs']+t['adversarial_epochs']: raise ValueError('Invalid epoch schedule')
    torch.backends.cudnn.benchmark=False
    env=provenance(device); df=dataset_fingerprint(manifest); cf=fingerprint(cfg)
    if env['git_status']: raise RuntimeError('Commit tracked code changes before running experiments')
    state=None; history=[]; best={}; mlid=None
    if resume:
        path=Path(resume).resolve()
        if path.name!='latest.pt' or path.parent.name!='checkpoints': raise ValueError('Resume requires checkpoints/latest.pt')
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state.get('schema_version')!=2: raise ValueError('Unsupported checkpoint schema')
        if (state['config_fingerprint'],state['dataset_fingerprint'],state['environment'])!=(cf,df,env): raise ValueError('Configuration, dataset or environment changed')
        out=path.parent.parent; history=state['history']; best=state['best_metrics']; mlid=state['mlflow_run_id']
        write_reports(out,history)
    else:
        out=Path(cfg['output_root'])/f"{cfg['experiment']['name']}_{time.time_ns()}"
        out.mkdir(parents=True,exist_ok=False)
        (out/'checkpoints').mkdir(); (out/'samples').mkdir()
        (out/'config.yaml').write_text(yaml.safe_dump(cfg))
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        (out/'environment.json').write_text(json.dumps(env,indent=2))
    train=ResearchDataset(manifest['train'][:cfg['data']['train_limit'] or None],cfg,True)
    val=ResearchDataset(manifest['validation'][:cfg['data']['validation_limit'] or None],cfg,False)
    g=build_generator(cfg).to(device)
    params=sum(p.numel() for p in g.parameters()); print('Generator parameters:',params,flush=True)
    metric=None
    if cfg['evaluation']['lpips']:
        import lpips
        metric=lpips.LPIPS(net='alex').eval().requires_grad_(False).to(device)
    tracker=None
    if cfg['tracking']['enabled']:
        import mlflow as tracker
        tracker.set_tracking_uri(cfg['tracking']['uri']); tracker.set_experiment(cfg['tracking']['experiment'])
        active=tracker.start_run(run_id=mlid) if mlid else tracker.start_run(run_name=out.name)
        mlid=active.info.run_id
    def sync():
        if device.type=='cuda': torch.cuda.synchronize()
    completed=len(history); initial=completed
    try:
        if tracker and not state:
            tracker.log_params({'config_fingerprint':cf,'dataset_fingerprint':df,'generator_parameters':params,'git':env['git']})
            for name in ('config.yaml','environment.json','manifest.json'): tracker.log_artifact(str(out/name))
        if state: g.load_state_dict(state['generator'])
        for phase,epochs in [('pretrain',t['pretrain_epochs']),('adversarial',t['adversarial_epochs'])]:
            offset=t['pretrain_epochs'] if phase=='adversarial' else 0
            start_epoch=max(0,completed-offset)
            if start_epoch>=epochs: continue
            if state and state['phase']!=phase:
                restore_rng(state); state=None
            d=vgg=do=None
            opt=torch.optim.Adam(g.parameters(),lr=t['pretrain_lr'] if phase=='pretrain' else t['generator_lr'])
            if phase=='adversarial':
                from models.Discriminator import Discriminator
                from models.VGGFeatureExtractor import VGGFeatureExtractor
                d=Discriminator(norm='none',operator='cnn').to(device)
                vgg=VGGFeatureExtractor().eval().to(device)
                do=torch.optim.Adam(d.parameters(),lr=t['discriminator_lr'])
            if state:
                if state['phase']==phase:
                    opt.load_state_dict(state['optimizer'])
                    if d is not None:
                        d.load_state_dict(state['discriminator']); do.load_state_dict(state['discriminator_optimizer'])
                    restore_rng(state)
                state=None
            for epoch in range(start_epoch,epochs):
                g.train(); train.epoch=offset+epoch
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
                reserved=torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else None
                completed=offset+epoch+1
                every=cfg['evaluation']['sample_every']; sample=out/'samples'/f'{phase}_{epoch+1:03d}.png' if every and (epoch==0 or (epoch+1)%every==0 or epoch+1==epochs) else None
                sync(); evstart=time.perf_counter(); metrics=evaluate(g,val,cfg,device,metric,sample); sync()
                row={'phase':phase,'epoch':epoch+1,'global_epoch':completed,'global_step':completed*len(loader),'train_seconds':elapsed,'eval_seconds':time.perf_counter()-evstart,'images_per_second':len(train)/elapsed,'peak_allocated_mib':peak,'peak_reserved_mib':reserved,'generator_parameters':params,**{k:float(np.mean([r[k] for r in losses])) for k in losses[0]},**metrics}
                row['elapsed_train_seconds']=sum(r['train_seconds'] for r in history)+elapsed
                if not all(np.isfinite(v) for v in row.values() if isinstance(v,(float,int))): raise FloatingPointError(row)
                history.append(row); print(row,flush=True)
                score=-row['lpips_rgb'] if phase=='adversarial' and 'lpips_rgb' in row else row['psnr_y']
                improved=phase not in best or score>best[phase]['score']
                if improved: best[phase]={'score':score,'epoch':epoch+1,'metric':'negative_lpips' if phase=='adversarial' and 'lpips_rgb' in row else 'psnr_y'}
                saved={'schema_version':2,'run_id':out.name,'generator':g.state_dict(),'optimizer':opt.state_dict(),'config':cfg,'phase':phase,'epoch':epoch+1,'global_epoch':completed,'global_step':row['global_step'],'history':history,'best_metrics':best,'config_fingerprint':cf,'dataset_fingerprint':df,'environment':env,'mlflow_run_id':mlid,'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
                if d is not None: saved.update(discriminator=d.state_dict(),discriminator_optimizer=do.state_dict())
                if improved: atomic_save(saved,out/'checkpoints'/f'best_{phase}.pt')
                atomic_save(saved,out/'checkpoints'/'latest.pt'); write_reports(out,history)
                if tracker:
                    tracker.log_metrics({k:v for k,v in row.items() if isinstance(v,(int,float))},step=completed)
                    if sample: tracker.log_artifact(str(sample),'samples')
                if stop_after and completed-initial>=stop_after and completed<t['pretrain_epochs']+t['adversarial_epochs']: return
        import shutil
        tmp=out/'checkpoints'/'final.tmp'; shutil.copyfile(out/'checkpoints'/'latest.pt',tmp); tmp.replace(out/'checkpoints'/'final.pt')
        if tracker:
            for name in ('metrics.csv','metrics.jsonl','summary.json'): tracker.log_artifact(str(out/name))
    finally:
        if tracker: tracker.end_run()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--audit-only',action='store_true'); p.add_argument('--resume'); p.add_argument('--stop-after',type=int); args=p.parse_args(); run(load_config(args.config),args.audit_only,args.resume,args.stop_after)
