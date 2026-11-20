"""Perfil de operadores forward/backward para SRGAN-CKAN.

Ejemplo:
python tools/profile_ckan_backward.py --checkpoint-final --output-dir benchmark_results/ops_on
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import KAN.KAN_Conv2d  # noqa: F401,E402
from models.Generator import Generator  # noqa: E402


def parse_degrees(value):
    try:
        degrees = tuple(int(x) for x in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Usa grados separados por comas, p. ej. 3,3,3') from exc
    if not degrees or any(d < 1 for d in degrees):
        raise argparse.ArgumentTypeError('Se requieren grados enteros positivos')
    return degrees


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def run_step(model, x, device):
    model.zero_grad(set_to_none=True)
    x.grad = None
    with record_function('CKAN_FORWARD'):
        y = model(x)
        loss = y.square().mean()
    sync(device)
    with record_function('CKAN_BACKWARD'):
        loss.backward()
    sync(device)
    return tuple(y.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degrees', type=parse_degrees, default=(3, 3, 3))
    parser.add_argument('--height', type=int, default=16)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--scale-factor', type=int, choices=(2, 4, 8), default=2)
    parser.add_argument('--norm', choices=('in', 'bn', 'none'), default='none')
    parser.add_argument('--grid-size', type=int, default=8)
    parser.add_argument('--external-degree', type=int, default=3)
    parser.add_argument('--chunk-pixels', type=int, default=8192)
    parser.add_argument('--projector-chunk-size', type=int, default=64)
    parser.add_argument('--projector-type', choices=('spline', 'linear'), default='spline')
    parser.add_argument('--checkpoint-final', action='store_true')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--top', type=int, default=35)
    parser.add_argument('--output-dir', type=Path, default=Path('benchmark_results/ops_off'))
    args = parser.parse_args()

    if min(args.height, args.width, args.batch, args.grid_size, args.chunk_pixels,
           args.projector_chunk_size, args.top) <= 0 or args.warmup < 0:
        parser.error('Dimensiones y fragmentos deben ser positivos; warmup puede ser cero')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA no disponible')

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    model = Generator(
        num_residual_blocks=len(args.degrees),
        scale_factor=args.scale_factor,
        norm=args.norm,
        spline_degrees=args.degrees,
        external_spline_degree=args.external_degree,
        grid_size=args.grid_size,
        projector_type=args.projector_type,
        chunk_pixels=args.chunk_pixels,
        projector_chunk_size=args.projector_chunk_size,
        checkpoint_final=args.checkpoint_final,
    ).to(device)
    model.train()
    x = torch.randn(args.batch, 3, args.height, args.width, device=device, requires_grad=True)
    count = sum(p.numel() for p in model.parameters())

    for _ in range(args.warmup):
        run_step(model, x, device)
    sync(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    activities = [ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, profile_memory=True, record_shapes=False,
                 with_stack=False) as prof:
        shape = run_step(model, x, device)
    sync(device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sort_key = 'self_device_time_total' if device.type == 'cuda' else 'self_cpu_time_total'
    table_time = prof.key_averages().table(sort_by=sort_key, row_limit=args.top)
    memory_key = 'self_device_memory_usage' if device.type == 'cuda' else 'self_cpu_memory_usage'
    table_memory = prof.key_averages().table(sort_by=memory_key, row_limit=args.top)
    (args.output_dir / 'operators_by_time.txt').write_text(table_time + '\n', encoding='utf-8')
    (args.output_dir / 'operators_by_memory.txt').write_text(table_memory + '\n', encoding='utf-8')
    prof.export_chrome_trace(str(args.output_dir / 'trace.json'))

    columns = ['key', 'count', 'self_cpu_time_total_us', 'cpu_time_total_us',
               'self_device_time_total_us', 'device_time_total_us',
               'self_cpu_memory_usage_bytes', 'cpu_memory_usage_bytes',
               'self_device_memory_usage_bytes', 'device_memory_usage_bytes']
    with (args.output_dir / 'operators.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for event in prof.key_averages():
            writer.writerow({
                'key': event.key,
                'count': event.count,
                'self_cpu_time_total_us': event.self_cpu_time_total,
                'cpu_time_total_us': event.cpu_time_total,
                'self_device_time_total_us': getattr(event, 'self_device_time_total', 0),
                'device_time_total_us': getattr(event, 'device_time_total', 0),
                'self_cpu_memory_usage_bytes': event.self_cpu_memory_usage,
                'cpu_memory_usage_bytes': event.cpu_memory_usage,
                'self_device_memory_usage_bytes': getattr(event, 'self_device_memory_usage', 0),
                'device_memory_usage_bytes': getattr(event, 'device_memory_usage', 0),
            })

    summary = {
        'checkpoint_final': args.checkpoint_final,
        'degrees': list(args.degrees),
        'norm': args.norm,
        'chunk_pixels': args.chunk_pixels,
        'projector_chunk_size': args.projector_chunk_size,
        'parameters': count,
        'output_shape': list(shape),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
        'note': 'Un solo paso perfilado; los tiempos incluyen sobrecarga del profiler.',
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('\nOperaciones por tiempo:\n' + table_time)
    print('\nOperaciones por memoria:\n' + table_memory)
    print(f'Archivos guardados en: {args.output_dir}')


if __name__ == '__main__':
    main()
