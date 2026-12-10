"""Etapa 14.2: diagnóstico de activaciones, sin entrenamiento."""
import argparse
import csv
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from train_ckan_exploratory import build_model
from train_ckan_early import load_images, make_patch
from KAN.KAN_Conv2d import KAN_Conv2d


def stats(x):
    x = x.detach().float()
    if not torch.isfinite(x).all():
        raise RuntimeError('Activación no finita')
    return dict(mean=x.mean().item(), std=x.std(unbiased=False).item(),
                min=x.min().item(), max=x.max().item(),
                rms=x.square().mean().sqrt().item(),
                outside_pct=100*((x < -1)|(x > 1)).float().mean().item())


def psnr(x, y):
    mse = (((x.double().clamp(-1,1)-y.double().clamp(-1,1))/2)**2).mean().item()
    return -10*math.log10(mse) if mse else math.inf


class Probe:
    def __init__(self, name, layer):
        self.name = name
        self.handles = [layer.register_forward_pre_hook(self.begin),
                        layer.KAN_NM.register_forward_pre_hook(self.project_begin),
                        layer.KAN_NM.base_linear.register_forward_hook(self.base),
                        layer.KAN_NM.register_forward_hook(self.project_end),
                        layer.register_forward_hook(self.end)]

    def begin(self, module, args):
        self.row = {f'in_{k}':v for k,v in stats(args[0]).items()}
        self.count = self.outside = self.nout = 0
        self.base_sq = self.spline_sq = 0.

    def project_begin(self, module, args):
        x = args[0]
        a,b = module.basis.grid_range
        self.count += x.numel()
        self.outside += ((x<a)|(x>b)).sum().item()
        self.chunks = []

    def base(self, module, args, out):
        self.chunks.append(out.detach().float())

    def project_end(self, module, args, out):
        base = torch.cat(self.chunks, dim=0)
        total = out.transpose(1,2).reshape(-1,module.out_features) if out.ndim == 3 else out
        total = total.float()
        if base.shape != total.shape:
            raise RuntimeError('Dimensiones incompatibles de las ramas')
        spline = total-base
        self.base_sq += base.square().sum(dtype=torch.float64).item()
        self.spline_sq += spline.square().sum(dtype=torch.float64).item()
        self.nout += total.numel()
        self.chunks.clear()

    def end(self, module, args, out):
        self.row.update({f'out_{k}':v for k,v in stats(out).items()})
        br = math.sqrt(self.base_sq/self.nout)
        sr = math.sqrt(self.spline_sq/self.nout)
        self.row.update(patch_outside_pct=100*self.outside/self.count,
                        base_rms=br, spline_rms=sr, spline_base_ratio=sr/(br+1e-12))

    def close(self):
        for h in self.handles:
            h.remove()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=Path('benchmark_results/stage14_checkpoint_hr128_100'))
    p.add_argument('--output-dir', type=Path, default=Path('benchmark_results/stage14_activation_diagnostics'))
    p.add_argument('--steps', type=int, nargs='+', default=[0,40,100])
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    layers, samples = [], []
    reference = None
    for step in a.steps:
        with torch.serialization.safe_globals(
            [torch.torch_version.TorchVersion]
        ):
            state = torch.load(
                a.run_dir / "checkpoints" / f"step_{step:06d}.pt",
                map_location="cpu",
                weights_only=True,
            )
        cfg = state['config']
        if state['step'] != step:
            raise RuntimeError('Paso del checkpoint incompatible')
        if reference is None:
            reference = cfg
            paths = [Path(x) for x in cfg['val_paths']]
            images = load_images(paths,cfg['hr_size'])
        elif cfg != reference:
            raise RuntimeError('Configuraciones de checkpoints diferentes')
        model = build_model(SimpleNamespace(**cfg)).cuda().eval()
        model.load_state_dict(state['model'], strict=True)
        probes = [Probe(n,m) for n,m in model.named_modules() if isinstance(m,KAN_Conv2d)]
        tanh = {}
        def tanh_hook(module, args, out):
            z = args[0].float()
            y = out.float()
            tanh.update({f'z_{k}':v for k,v in stats(z).items()})
            tanh.update(sat_pct=100*(y.abs()>=0.99).float().mean().item(),
                        z_abs_gt3_pct=100*(z.abs()>3).float().mean().item(),
                        tanh_derivative_mean=(1-y.square()).mean().item())
        handle = model.final[1].register_forward_hook(tanh_hook)
        try:
            with torch.inference_mode():
                for i in range(len(images)):
                    lr,hr = make_patch(images,i+1,cfg['hr_size'],cfg['scale'],cfg['seed']+200000)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred = model(lr.cuda()).float().cpu()
                    if pred.shape != hr.shape or not torch.isfinite(pred).all():
                        raise RuntimeError('Predicción inválida')
                    bic = F.interpolate(lr,size=hr.shape[-2:],mode='bicubic',align_corners=False).clamp(-1,1)
                    meta = dict(step=step,sample=i+1,image=str(paths[(i+1)%len(images)]))
                    for probe in probes:
                        layers.append(dict(**meta,layer=probe.name,**probe.row))
                    row = dict(**meta,psnr_sr=psnr(pred,hr),psnr_bicubic=psnr(bic,hr),**tanh)
                    for j,c in enumerate('RGB'):
                        row[f'hr_{c}_mean'] = hr[:,j].mean().item()
                        row[f'sr_{c}_mean'] = pred[:,j].mean().item()
                        row[f'bias_{c}'] = (pred[:,j]-hr[:,j]).mean().item()
                    samples.append(row)
                    print(f"step={step:03d} sample={i+1} PSNR={row['psnr_sr']:.4f} bicubic={row['psnr_bicubic']:.4f} saturation={row['sat_pct']:.3f}%",flush=True)
        finally:
            handle.remove()
            for probe in probes:
                probe.close()
        del model, probes, state
        write_csv(a.output_dir/'layers.csv',layers)
        write_csv(a.output_dir/'samples.csv',samples)
    print(f'Registros CKAN: {len(layers)}; muestras: {len(samples)}')
    print(f'Resultados: {a.output_dir}')


if __name__ == '__main__':
    main()
