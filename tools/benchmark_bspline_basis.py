#!/usr/bin/env python3
"""Microbenchmark reproducible de BSplineBasis frente a BSplineBasisOptimized.

Ejecutar desde la raíz del repositorio:
 python tools/benchmark_bspline_basis.py --device cuda --output-dir benchmark_results/basis_stage11

Mide forward (sin grafo), backward aislado (grafo previamente construido),
forward+backward y pico de memoria de un paso de entrenamiento. Los valores
son medianas de repeticiones sincronizadas; NO incluyen profiler.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

# Permite ejecutarlo como `python tools/benchmark_bspline_basis.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from KAN.BSplineBasis import BSplineBasis
from KAN.BSplineBasisOptimized import BSplineBasisOptimized


def parse_ints(raw: str) -> list[int]:
    vals = [int(s.strip()) for s in raw.split(',')]
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError('Se requieren enteros positivos separados por coma')
    return vals


def sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(fn, device: torch.device) -> float:
    """Tiempo de pared sincronizado en ms (incluye lanzamientos CPU)."""
    sync(device)
    start = time.perf_counter()
    fn()
    sync(device)
    return (time.perf_counter() - start) * 1000.0


def measure_one(model: torch.nn.Module, x: torch.Tensor, upstream: torch.Tensor,
                warmup: int, repeat: int) -> dict:
    device = x.device

    def forward():
        with torch.no_grad():
            return model(x)

    def backward():
        # Construir grafo fuera de la región medida, para aislar backward.
        xi = x.detach().requires_grad_(True)
        out = model(xi)
        sync(device)
        return timed(lambda: torch.autograd.backward(out, grad_tensors=upstream), device)

    def training_step():
        xi = x.detach().requires_grad_(True)
        out = model(xi)
        torch.autograd.backward(out, grad_tensors=upstream)

    for _ in range(warmup):
        forward()
        backward()
        training_step()
    sync(device)

    samples: dict[str, list[float]] = {'forward_ms': [], 'backward_ms': [], 'total_ms': []}
    # Intercalar métricas para mitigar deriva térmica temporal.
    for _ in range(repeat):
        samples['forward_ms'].append(timed(forward, device))
        samples['backward_ms'].append(backward())
        samples['total_ms'].append(timed(training_step, device))

    if device.type == 'cuda':
        # El pico incluye buffers del módulo, entrada, gradiente de salida,
        # grafo y tensores temporales del paso. No equivale a VRAM de SRGAN.
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        training_step()
        sync(device)
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
    else:
        peak_alloc = None
        peak_reserved = None

    result = {
        key: statistics.median(values)
        for key, values in samples.items()
    }
    result.update({
        'forward_min_ms': min(samples['forward_ms']),
        'backward_min_ms': min(samples['backward_ms']),
        'total_min_ms': min(samples['total_ms']),
        'peak_allocated_bytes': peak_alloc,
        'peak_reserved_bytes': peak_reserved,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--degrees', type=parse_ints, default=[1, 2, 3, 4])
    parser.add_argument('--sizes', type=parse_ints, default=[1024, 4096, 16384])
    parser.add_argument('--grid-size', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=30)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--output-dir', type=Path,
                        default=Path('benchmark_results/basis_stage11'))
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA no está disponible')
    if args.grid_size < 1 or args.warmup < 0 or args.repeat < 1:
        parser.error('grid-size >= 1, warmup >= 0 y repeat >= 1')

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f'Dispositivo: {device} | PyTorch: {torch.__version__}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(device)}')

    for degree in args.degrees:
        for size in args.sizes:
            # Misma entrada y gradiente upstream para ambas implementaciones.
            # Los puntos se muestrean en el interior; no se fuerzan nudos exactos.
            x = (torch.rand(size, device=device, dtype=torch.float32) * 1.8 - 0.9)
            n_basis = args.grid_size + degree
            upstream = torch.randn(size, n_basis, device=device, dtype=torch.float32)
            models = {
                'original': BSplineBasis(args.grid_size, degree).to(device),
                'optimized': BSplineBasisOptimized(args.grid_size, degree).to(device),
            }
            with torch.no_grad():
                torch.testing.assert_close(models['original'](x), models['optimized'](x),
                                           rtol=1e-5, atol=2e-5)
            order = list(models)
            random.shuffle(order)
            case = {}
            for name in order:
                result = measure_one(models[name], x, upstream, args.warmup, args.repeat)
                row = {'degree': degree, 'elements': size, 'implementation': name, **result}
                rows.append(row)
                case[name] = result
            ref, opt = case['original'], case['optimized']
            sf = ref['forward_ms'] / opt['forward_ms']
            sb = ref['backward_ms'] / opt['backward_ms']
            st = ref['total_ms'] / opt['total_ms']
            print(f'd={degree} N={size:6d} | speedup fwd={sf:.3f}x '
                  f'bwd={sb:.3f}x total={st:.3f}x | '
                  f'original={ref["total_ms"]:.3f} ms '
                  f'optimized={opt["total_ms"]:.3f} ms', flush=True)

    csv_path = args.output_dir / 'benchmark_bspline_basis.csv'
    json_path = args.output_dir / 'benchmark_bspline_basis.json'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'torch_version': torch.__version__,
        'degrees': args.degrees, 'sizes': args.sizes,
        'grid_size': args.grid_size, 'warmup': args.warmup,
        'repeat': args.repeat, 'seed': args.seed,
        'timing': 'synchronized wall-clock; median of repetitions',
        'rows': rows,
    }
    json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nResultados: {csv_path} y {json_path}')


if __name__ == '__main__':
    main()
