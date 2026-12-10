"""Etapa 14.3: ajuste de un parche fijo; no mide generalización."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from train_ckan_exploratory import build_model, save_visuals, save_checkpoint
from train_ckan_early import load_images, make_patch, gradient_norm, set_seed
from diagnose_activations import Probe, psnr
from KAN.KAN_Conv2d import KAN_Conv2d


def append_rows(path, rows):
    with path.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=Path('benchmark_results/stage14_checkpoint_hr128_100'))
    p.add_argument('--output-dir', type=Path, default=Path('benchmark_results/stage14_overfit_sample01'))
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--eval-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=50)
    a = p.parse_args()
    if min(a.steps, a.eval_every, a.save_every) < 1:
        p.error('Los intervalos y pasos deben ser positivos')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error('Se requiere CUDA con BF16')
    source = a.run_dir / 'checkpoints/step_000000.pt'
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state = torch.load(source, map_location='cpu', weights_only=True)
    cfg = dict(state['config'])
    expected = dict(blocks=4, scale=4, hr_size=128, backend='optimized', seed=123, checkpoint_chunks=True)
    if state['step'] != 0 or any(cfg.get(k) != v for k,v in expected.items()):
        raise RuntimeError('Configuración inicial incompatible con etapa 14.3')
    paths = [Path(x) for x in cfg['val_paths']]
    if len(paths) != 4 or paths[1].name != '0002.png':
        raise RuntimeError('Orden de validación distinto al diagnóstico')
    set_seed(cfg['seed'])
    images = load_images(paths, cfg['hr_size'])
    lr_cpu, hr_cpu = make_patch(images, 1, cfg['hr_size'], cfg['scale'], cfg['seed']+200000)
    bic = F.interpolate(lr_cpu, size=hr_cpu.shape[-2:], mode='bicubic', align_corners=False).clamp(-1,1)
    bic_psnr = psnr(bic, hr_cpu)
    if abs(bic_psnr-44.0765) > 0.02:
        raise RuntimeError(f'Parche distinto: PSNR bicúbica={bic_psnr}')
    model = build_model(SimpleNamespace(**cfg)).cuda()
    model.load_state_dict(state['model'], strict=True)
    del state
    if not all(m.KAN_NM.checkpoint_chunks for m in model.modules() if isinstance(m,KAN_Conv2d)):
        raise RuntimeError('Checkpointing de fragmentos no activado')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9,0.999))
    lr, hr = lr_cpu.cuda(), hr_cpu.cuda()
    model.eval()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        initial = model(lr).float().cpu()
    if abs(psnr(initial,hr_cpu)-10.2386)>0.02:
        raise RuntimeError('PSNR inicial no coincide con el diagnóstico')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    meta = dict(cfg, torch=str(torch.__version__), experiment='fixed_patch_fit', source_checkpoint=str(source.resolve()), source_image=str(paths[1]), patch_step=1, patch_seed=cfg['seed']+200000, lr=1e-4, steps=a.steps, eval_every=a.eval_every, save_every=a.save_every, bicubic_psnr=bic_psnr)
    for name,t in [('lr',lr_cpu),('hr',hr_cpu)]:
        meta[name+'_sha256']=hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
    (a.output_dir/'config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    torch.save({'lr':lr_cpu,'hr':hr_cpu},a.output_dir/'fixed_patch.pt')

    def evaluate(step):
        model.eval()
        probes = [Probe(n,m) for n,m in model.named_modules() if isinstance(m,KAN_Conv2d)]
        try:
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                pred = model(lr).float().cpu()
            if not torch.isfinite(pred).all():
                raise RuntimeError('Predicción no finita')
            err = (pred.double()-hr_cpu.double())/2
            mse = err.square().mean().item()
            bias = err.mean(dim=(0,2,3))
            bias_mse = bias.square().mean().item()
            row = dict(step=step, psnr_sr=psnr(pred,hr_cpu), psnr_bicubic=bic_psnr, mse_rgb=mse, bias_R=bias[0].item(), bias_G=bias[1].item(), bias_B=bias[2].item(), bias_mse=bias_mse, bias_fraction=bias_mse/mse if mse else 0., saturation_pct=100*(pred.abs()>=.99).float().mean().item())
            append_rows(a.output_dir/'samples.csv',[row])
            append_rows(a.output_dir/'layers.csv',[dict(step=step,layer=q.name,**q.row) for q in probes])
            save_visuals(a.output_dir/'samples'/f'step_{step:06d}',1,lr_cpu,pred,hr_cpu)
            print(f"  AJUSTE step={step} PSNR={row['psnr_sr']:.4f} dB bias_fraction={row['bias_fraction']:.4f}",flush=True)
        finally:
            for q in probes:
                q.close()
            model.train()

    evaluate(0)
    save_checkpoint(a.output_dir/'checkpoints/step_000000.pt',model,optimizer,0,meta)
    for step in range(1,a.steps+1):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(lr)
            loss=F.mse_loss(pred.float(),hr.float())
        if not torch.isfinite(loss):
            raise RuntimeError(f'Loss no finita: {step}')
        loss.backward()
        grad=gradient_norm(model)
        optimizer.step()
        torch.cuda.synchronize()
        row=dict(step=step,loss=loss.item(),grad_norm=grad,step_ms=(time.perf_counter()-start)*1000,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        append_rows(a.output_dir/'training.csv',[row])
        del pred,loss
        if step==1 or step%10==0 or step==a.steps:
            print(f"step={step:05d} loss={row['loss']:.6f} grad={grad:.5f} time={row['step_ms']:.1f}ms VRAM={row['peak_allocated_mib']:.1f}MiB",flush=True)
        if step%a.eval_every==0 or step==a.steps:
            evaluate(step)
        if step%a.save_every==0 or step==a.steps:
            save_checkpoint(a.output_dir/'checkpoints'/f'step_{step:06d}.pt',model,optimizer,step,meta)
    print(f'Finalizado: {a.output_dir}')


if __name__=='__main__':
    main()
