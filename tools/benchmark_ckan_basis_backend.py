#!/usr/bin/env python3
"""Etapa 11.3C: comparación pareada del generador CKAN por backend.
Ejecutar desde la raíz del repositorio. No modifica pesos ni archivos del modelo.
"""
import argparse
import csv
import gc
import json
import random
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
# Al copiar el script a tools/ dentro del repositorio, ROOT será la raíz.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Este import registra nn.KAN_Conv2d para Generator/ResidualBlock.
import KAN.KAN_Conv2d  # noqa: F401, E402
from models.Generator import Generator  # noqa: E402


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timestamp(device):
    sync(device)
    import time
    return time.perf_counter()


def summarize(samples):
    s = sorted(samples)
    return {'median_ms': statistics.median(s),
            'min_ms': s[0], 'max_ms': s[-1],
            'p25_ms': s[int((len(s)-1)*0.25)],
            'p75_ms': s[int((len(s)-1)*0.75)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeat', type=int, default=30)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--input-size', type=int, default=16)
    p.add_argument('--chunk-pixels', type=int, default=8192)
    p.add_argument('--projector-chunk-size', type=int, default=64)
    p.add_argument('--output-dir', default='benchmark_results/generator_stage11')
    args = p.parse_args()
    if args.warmup < 0 or args.repeat < 2 or args.blocks < 1 or args.input_size < 1:
        p.error('warmup >= 0, repeat >= 2, blocks >= 1, input-size >= 1')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA no disponible')
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    config = dict(num_residual_blocks=args.blocks, scale_factor=2, norm='none',
                  spline_degrees=(3,) * args.blocks, external_spline_degree=3,
                  grid_size=8, projector_type='spline',
                  chunk_pixels=args.chunk_pixels,
                  projector_chunk_size=args.projector_chunk_size,
                  checkpoint_final=False)
    models = {}
    for backend in ('original', 'optimized'):
        models[backend] = Generator(**config, basis_backend=backend).to(device).train()
    # Compartir estado de parámetros y buffers compatibles.
    models['optimized'].load_state_dict(models['original'].state_dict(), strict=True)
    x = torch.randn(1, 3, args.input_size, args.input_size, device=device)
    target = torch.randn(1, 3, args.input_size * 2, args.input_size * 2, device=device)
    def loss_fn(model):
        return (model(x) - target).square().mean()

    # Verificación preliminar: no mide rendimiento.
    with torch.no_grad():
        a = models['original'](x)
        b = models['optimized'](x)
        max_abs = (a-b).abs().max().item()
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-4)
    del a, b
    print(f'Dispositivo: {device} | PyTorch: {torch.__version__}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(device)}')
    print(f'Diferencia máxima forward: {max_abs:.6g}')
    print('Nota: checkpoint_sequential residual permanece activo en ambos modelos.')

    # Medición completa por paso: forward + backward con grafo nuevo.
    # El pico CUDA incluye parámetros y buffers residentes de ambos modelos.
    data = {k: {'forward_ms': [], 'backward_ms': [], 'total_ms': [],
                'peak_allocated_bytes': [], 'peak_reserved_bytes': []}
            for k in models}
    total_rounds = args.warmup + args.repeat
    for i in range(total_rounds):
        order = ('original', 'optimized') if i % 2 == 0 else ('optimized', 'original')
        for backend in order:
            model = models[backend]
            model.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            t0 = timestamp(device)
            loss = loss_fn(model)
            t1 = timestamp(device)
            loss.backward()
            t2 = timestamp(device)
            if i >= args.warmup:
                data[backend]['forward_ms'].append((t1-t0)*1000)
                data[backend]['backward_ms'].append((t2-t1)*1000)
                data[backend]['total_ms'].append((t2-t0)*1000)
                if device.type == 'cuda':
                    data[backend]['peak_allocated_bytes'].append(
                        torch.cuda.max_memory_allocated(device))
                    data[backend]['peak_reserved_bytes'].append(
                        torch.cuda.max_memory_reserved(device))
            del loss
            model.zero_grad(set_to_none=True)
        if i >= args.warmup:
            j = i - args.warmup + 1
            print(f'Ronda {j}/{args.repeat}', flush=True)

    results = {'config': vars(args), 'torch': str(torch.__version__),
               'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               'max_abs_forward': max_abs, 'models': {}, 'speedups': {}}
    for backend in models:
        results['models'][backend] = {
            key: summarize(values) for key, values in data[backend].items() if values}
    for key in ('forward_ms', 'backward_ms', 'total_ms'):
        original = results['models']['original'][key]['median_ms']
        optimized = results['models']['optimized'][key]['median_ms']
        results['speedups'][key] = original / optimized
    print('\nMEDIANAS (ms):')
    for key in ('forward_ms', 'backward_ms', 'total_ms'):
        o = results['models']['original'][key]['median_ms']
        z = results['models']['optimized'][key]['median_ms']
        print(f'  {key:12s} original={o:.4f} optimized={z:.4f} speedup={o/z:.3f}x')
    if device.type == 'cuda':
        for backend in models:
            mb = results['models'][backend]['peak_allocated_bytes']['median_ms']/1024**2
            print(f'  {backend} peak_allocated={mb:.2f} MiB (incluye ambos modelos residentes)')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/'benchmark_ckan_basis_backend.json').write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    with (out/'benchmark_ckan_basis_backend.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['backend', 'iteration', 'forward_ms', 'backward_ms', 'total_ms',
                         'peak_allocated_bytes', 'peak_reserved_bytes'])
        for backend, measures in data.items():
            for j in range(args.repeat):
                writer.writerow([backend, j+1, measures['forward_ms'][j],
                                 measures['backward_ms'][j], measures['total_ms'][j],
                                 measures['peak_allocated_bytes'][j] if device.type == 'cuda' else '',
                                 measures['peak_reserved_bytes'][j] if device.type == 'cuda' else ''])
    print(f'\nResultados: {out}')


if __name__ == '__main__':
    main()
