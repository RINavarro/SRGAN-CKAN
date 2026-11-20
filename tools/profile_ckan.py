"""Perfil reproducible de coste computacional para SRGAN-CKAN.

Ejemplo: python tools/profile_ckan.py --profiles 2,3,4 3,3,3 2,3,4 --height 8 --width 8 --steps 2
Cada perfil define d_l por bloque residual. Las capas externas mantienen d_ext.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Registro de nn.KAN_Conv2d antes de importar Generator.
import KAN.KAN_Conv2d  # noqa: F401, E402
from models.Generator import Generator  # noqa: E402


def parse_profile(value):
    try:
        degrees = tuple(int(v.strip()) for v in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Usa grados separados por comas, p.ej. 2,3,4') from exc
    if not degrees or any(d < 1 for d in degrees):
        raise argparse.ArgumentTypeError('Los grados deben ser enteros positivos')
    return degrees


def parameter_stats(model):
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bytes_params = sum(p.numel() * p.element_size() for p in model.parameters())
    bytes_buffers = sum(b.numel() * b.element_size() for b in model.buffers())
    return params, trainable, bytes_params, bytes_buffers


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def benchmark(profile, args, device):
    row = dict(profile=','.join(map(str, profile)), blocks=len(profile),
               projector_type=args.projector_type, device=str(device),
               height=args.height, width=args.width, batch=args.batch,
               scale_factor=args.scale_factor, external_degree=args.external_degree,
               grid_size=args.grid_size, steps=args.steps, backward=args.backward,
               status='ok', error='')
    row.update(
        norm=args.norm,
        chunk_pixels=args.chunk_pixels,
        projector_chunk_size=args.projector_chunk_size,
        checkpoint_final=args.checkpoint_final,
        seed=args.seed,
        warmup=args.warmup,
    )
    model = None
    try:
        torch.manual_seed(args.seed)
        model = Generator(num_residual_blocks=len(profile), scale_factor=args.scale_factor,
                          norm=args.norm, spline_degrees=profile,
                          external_spline_degree=args.external_degree,
                          grid_size=args.grid_size, projector_type=args.projector_type,
                          chunk_pixels=args.chunk_pixels,
                          projector_chunk_size=args.projector_chunk_size,
                          checkpoint_final=args.checkpoint_final,).to(device)
        row['params'], row['trainable_params'], row['parameter_bytes'], row['buffer_bytes'] = parameter_stats(model)
        model.train(args.backward)
        x = torch.randn(args.batch, 3, args.height, args.width, device=device,
                        requires_grad=args.backward)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        def iteration():
            if args.backward:
                model.zero_grad(set_to_none=True)
                x.grad = None

                synchronize(device)
                start_forward = time.perf_counter()

                y = model(x)
                loss = y.square().mean()

                synchronize(device)
                end_forward = time.perf_counter()

                loss.backward()

                synchronize(device)
                end_backward = time.perf_counter()

                return (
                    tuple(y.shape),
                    (end_forward - start_forward) * 1000,
                    (end_backward - end_forward) * 1000,
                )

            with torch.inference_mode():
                synchronize(device)
                start_forward = time.perf_counter()

                y = model(x)

                synchronize(device)
                end_forward = time.perf_counter()

            return (
                tuple(y.shape),
                (end_forward - start_forward) * 1000,
                0.0,
            )

        for _ in range(args.warmup):
            shape, _, _ = iteration()

        synchronize(device)

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        forward_samples = []
        backward_samples = []
        total_samples = []

        for _ in range(args.steps):
            shape, forward_ms, backward_ms = iteration()

            forward_samples.append(forward_ms)
            backward_samples.append(backward_ms)
            total_samples.append(forward_ms + backward_ms)

        row['output_shape'] = 'x'.join(map(str, shape))

        row['forward_mean_ms'] = sum(forward_samples) / len(forward_samples)
        row['backward_mean_ms'] = sum(backward_samples) / len(backward_samples)

        row['latency_mean_ms'] = sum(total_samples) / len(total_samples)
        row['latency_min_ms'] = min(total_samples)
        row['latency_max_ms'] = max(total_samples)

        if device.type == 'cuda':
            row['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            row['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        else:
            row['peak_allocated_bytes'] = ''
            row['peak_reserved_bytes'] = ''
    except (RuntimeError, ValueError) as exc:
        row['status'] = 'error'
        row['error'] = str(exc).splitlines()[0][:500]
        if device.type == 'cuda' and 'out of memory' not in str(exc).lower():
            raise
    finally:
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=parse_profile, default=[(2,), (3,), (4,)])
    parser.add_argument('--projector-type', choices=('spline', 'linear'), default='spline')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--height', type=int, default=8)
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--scale-factor', type=int, choices=(2, 4, 8), default=2)
    parser.add_argument('--external-degree', type=int, default=3)
    parser.add_argument('--grid-size', type=int, default=8)
    parser.add_argument('--chunk-pixels', type=int, default=128)
    parser.add_argument('--projector-chunk-size', type=int, default=16)
    parser.add_argument('--norm', choices=('in', 'bn', 'none'), default='none')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--backward', action='store_true')
    parser.add_argument('--checkpoint-final',action='store_true',help='Activa checkpointing en la capa CKAN final durante entrenamiento.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('benchmark_results/ckan_profiles.csv'))
    args = parser.parse_args(argv)
    if min(args.height, args.width, args.batch, args.grid_size, args.chunk_pixels,
           args.projector_chunk_size, args.steps) <= 0 or args.warmup < 0:
        parser.error('Dimensiones, pasos y tamaños deben ser positivos; warmup puede ser 0')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA no disponible')
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available()) else
                          'cpu' if args.device == 'auto' else args.device)
    rows = []
    for profile in args.profiles:
        print(f'Perfil {profile} ({device}, backward={args.backward})', flush=True)
        row = benchmark(profile, args, device)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'CSV: {args.output}')


if __name__ == '__main__':
    main()
