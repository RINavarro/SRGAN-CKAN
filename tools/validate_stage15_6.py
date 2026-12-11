"""Isolated M2 validation; run from repository root. Trusted local checkpoints only."""
import argparse, copy, json, math, subprocess, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from configuration import build_generator
from training.precision import autocast
from data_pipeline.research_dataset import ResearchDataset

CASES = {'reference': (64, True), 'A': (64, False), 'B': (256, False)}
JOBS = [('pretrain',p,c) for p,cs in [('bf16',CASES),('fp32',('reference','B'))] for c in cs] + [('adversarial','bf16',c) for c in CASES]

def compare(a,b):
    if a.keys()!=b.keys(): raise ValueError('Different tensor keys')
    aa=bb=ab=dd=maximum=0.; exact=0
    for k in a:
        x=a[k].double().flatten(); y=b[k].double().flatten(); d=x-y
        aa+=x.dot(x).item(); bb+=y.dot(y).item(); ab+=x.dot(y).item(); dd+=d.dot(d).item()
        maximum=max(maximum,d.abs().max().item()); exact+=int(torch.equal(a[k],b[k]))
    return dict(relative_l2=math.sqrt(dd)/math.sqrt(aa) if aa else (0. if dd==0 else None), cosine=ab/math.sqrt(aa*bb) if aa and bb else None, max_abs=maximum, exact_tensors=exact, tensors=len(a), reference_l2=math.sqrt(aa), candidate_l2=math.sqrt(bb))

def snapshot(g): return {n:p.detach().cpu().clone() for n,p in g.named_parameters()}
def gradients(g): return {n:p.grad.detach().cpu().clone() for n,p in g.named_parameters() if p.grad is not None}
def worker(args):
    phase,precision,case=args.job; out=args.output; tag=f'{phase}_{precision}_{case}'
    result=dict(phase=phase,precision=precision,case=case,status='ok')
    try:
        state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if state['schema_version']!=2 or state['phase']!='pretrain' or state['epoch']!=5: raise ValueError('Expected schema 2 pretrain epoch 5')
        cfg=copy.deepcopy(state['config']); t=cfg['training']; t['precision']=precision
        if cfg['experiment']['name']!='hybrid_uniform': raise ValueError('Expected hybrid_uniform')
        chunk,flag=CASES[case]; cfg['model'].update(projector_chunk_size=chunk,checkpoint_chunks=flag,checkpoint_final=flag,residual_checkpointing=flag)
        torch.manual_seed(cfg['experiment']['seed']); torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        g=build_generator(cfg).cuda().train(); g.load_state_dict(state['generator'],strict=True)
        opt=torch.optim.Adam(g.parameters(),lr=t['pretrain_lr'] if phase=='pretrain' else t['generator_lr'])
        if phase=='pretrain': opt.load_state_dict(state['optimizer'])
        # Fixed real training crop, same for every process; no dataset mutation.
        ds=ResearchDataset([{'path':str(args.image.resolve())}],cfg,training=False)
        lr,hr=ds[0]; lr=lr.unsqueeze(0).cuda(); hr=hr.unsqueeze(0).cuda()
        before=snapshot(g); d=vgg=do=None
        if phase=='adversarial':
            from models.Discriminator import Discriminator
            from models.VGGFeatureExtractor import VGGFeatureExtractor
            torch.manual_seed(cfg['experiment']['seed']+100)
            d=Discriminator(norm='none',operator='cnn').cuda().train(); vgg=VGGFeatureExtractor().eval().cuda()
            do=torch.optim.Adam(d.parameters(),lr=t['discriminator_lr'])
            from training.adversarial import step
        del state
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        if phase=='pretrain':
            lr.requires_grad_(True); opt.zero_grad(set_to_none=True)
            with autocast(lr.device,precision): y=g(lr)
            loss=F.mse_loss(y.float(),hr); loss.backward(); opt.step()
            losses={'pixel':loss.item()}
        else:
            losses=step(g,d,vgg,opt,do,lr,hr,t)
        torch.cuda.synchronize(); result.update(seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,losses=losses)
        after=snapshot(g); tensors={'weights':before,'gradients':gradients(g),'updates':{n:after[n]-before[n] for n in before}}
        if phase=='pretrain': tensors.update(output={'output':y.detach().cpu()},input_gradient={'input':lr.grad.detach().cpu()},loss={'loss':loss.detach().cpu()})
        if len(tensors['gradients'])!=len(before): raise RuntimeError('Missing generator gradients')
        if not all(torch.isfinite(v).all().item() for group in tensors.values() for v in group.values()) or not all(math.isfinite(v) for v in losses.values()): raise RuntimeError('Nonfinite result')
        ref=out/f'{phase}_{precision}_reference.pt'
        if case=='reference': torch.save(tensors,ref)
        else:
            baseline=torch.load(ref,map_location='cpu',weights_only=True)
            result['comparison']={k:compare(baseline[k],v) for k,v in tensors.items()}
            if result['comparison']['weights']['exact_tensors']!=len(before): raise RuntimeError('Initial weights differ')
    except torch.cuda.OutOfMemoryError as e: result.update(status='oom',error=str(e))
    except Exception as e: result.update(status='error',error=repr(e))
    (out/f'{tag}.json').write_text(json.dumps(result,indent=2,allow_nan=False)); print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    return int(result['status']!='ok')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--image',type=Path,required=True); p.add_argument('--output',type=Path,default=Path('benchmark_results/stage15_6_validation')); p.add_argument('--job',nargs=3,help=argparse.SUPPRESS); a=p.parse_args()
    if not a.checkpoint.is_file() or not a.image.is_file(): p.error('Checkpoint and image must exist')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): p.error('CUDA BF16 required')
    if a.job: return worker(a)
    a.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for job in JOBS:
        phase,precision,case=job
        if case!='reference' and not (a.output/f'{phase}_{precision}_reference.pt').exists():
            results.append(dict(phase=phase,precision=precision,case=case,status='skipped_no_reference')); continue
        proc=subprocess.run([sys.executable,'-m','tools.validate_stage15_6','--checkpoint',str(a.checkpoint),'--image',str(a.image),'--output',str(a.output),'--job',*job])
        path=a.output/f'{phase}_{precision}_{case}.json'
        results.append(json.loads(path.read_text()) if path.exists() else dict(phase=phase,precision=precision,case=case,status='process_failed',returncode=proc.returncode))
    (a.output/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)); return int(any(r['status']!='ok' for r in results))
if __name__=='__main__': sys.exit(main())
