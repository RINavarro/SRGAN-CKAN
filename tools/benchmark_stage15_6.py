"""Full M2 synthetic pretrain benchmark. Run from repository root, after training stops."""
import argparse
import copy
import json
import statistics
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from configuration import load_config, build_generator
from training.precision import autocast

CASES = {'reference': (64, True), 'A': (64, False), 'B': (256, False), 'C': (576, False)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASES, required=True)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--output', type=Path, default=Path('benchmark_results/stage15_6'))
    p.add_argument('--profile', action='store_true')
    args = p.parse_args()
    if args.warmup < 1 or args.steps < 1: p.error('positive warmup and steps required')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): p.error('CUDA BF16 required')
    cfg = load_config('configs/hybrid_uniform.yaml')
    seed = cfg['experiment']['seed']; torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    chunk, checked = CASES[args.case]
    cfg['model'].update(projector_chunk_size=chunk, checkpoint_chunks=checked,
                        residual_checkpointing=checked, checkpoint_final=checked)
    g = build_generator(cfg).cuda().train()
    size = cfg['data']['hr_size']; scale = cfg['model']['scale']
    rng = torch.Generator().manual_seed(seed + 1)
    hr = (torch.rand(1, 3, size, size, generator=rng)*2-1).cuda()
    lr = F.interpolate(hr, size=(size//scale, size//scale), mode='bicubic', align_corners=False, antialias=cfg['data']['antialias']).clamp(-1,1)
    opt = torch.optim.Adam(g.parameters(), lr=cfg['training']['pretrain_lr'])
    sync = torch.cuda.synchronize
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'case':args.case, 'config':cfg, 'torch':str(torch.__version__), 'gpu':torch.cuda.get_device_name(), 'status':'ok'}
    def forward():
        with autocast(lr.device, cfg['training']['precision']): y = g(lr)
        return y, F.mse_loss(y.float(), hr)
    def step(split=False):
        opt.zero_grad(set_to_none=True)
        sync(); t0=time.perf_counter()
        y, loss=forward()
        if split: sync(); t1=time.perf_counter()
        loss.backward()
        if split: sync(); t2=time.perf_counter()
        opt.step(); sync(); t3=time.perf_counter()
        if not torch.isfinite(loss).item(): raise RuntimeError('nonfinite loss')
        return [t3-t0,t1-t0,t2-t1,t3-t2] if split else t3-t0
    try:
        # Compare initial forward and all gradients before optimizer updates.
        x=lr.detach().requires_grad_(True)
        with autocast(x.device,cfg['training']['precision']): y=g(x)
        loss=F.mse_loss(y.float(),hr); loss.backward()
        snapshot={'output':y.detach().cpu(), 'loss':loss.detach().cpu(), 'input_grad':x.grad.detach().cpu()}
        snapshot.update({'grad:'+n:p.grad.detach().cpu() for n,p in g.named_parameters()})
        snapshot.update({'weight:'+n:p.detach().cpu() for n,p in g.named_parameters()})
        if not all(torch.isfinite(v).all().item() for v in snapshot.values()): raise RuntimeError('nonfinite snapshot')
        refpath=args.output/'reference.pt'
        if args.case=='reference': torch.save(snapshot,refpath)
        else:
            ref=torch.load(refpath,map_location='cpu',weights_only=True)
            if ref.keys()!=snapshot.keys(): raise RuntimeError('snapshot keys differ')
            errors={}
            for k,a in ref.items():
                b=snapshot[k]; delta=(a.float()-b.float()); norm=a.float().norm().item()
                errors[k]={'max_abs':delta.abs().max().item(),'relative_l2':delta.norm().item()/max(norm,1e-12),'exact':torch.equal(a,b)}
                if k.startswith('weight:') and not errors[k]['exact']: raise RuntimeError('initial weights differ: '+k)
            result['equivalence_errors']=errors
            del ref
        del snapshot,x,y,loss
        opt.zero_grad(set_to_none=True)
        for _ in range(args.warmup): step()
        sync(); torch.cuda.reset_peak_memory_stats()
        times=[step() for _ in range(args.steps)]
        result.update(step_seconds=times, median_step_seconds=statistics.median(times), images_per_second=len(times)/sum(times), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        split=[step(True) for _ in range(args.steps)]
        result['synchronized_phase_medians_seconds']=dict(zip(['total','forward','backward','optimizer'],map(statistics.median,zip(*split))))
        if args.profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof: step()
            prof.export_chrome_trace(str(args.output/f'{args.case}_trace.json'))
            (args.output/f'{args.case}_profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=30))
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status='oom',error=str(exc))
    (args.output/f'{args.case}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('config','equivalence_errors')},indent=2))

if __name__=='__main__': main()
