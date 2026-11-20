"""Diagnóstico de memoria CKAN, sin cambiar los modelos ni el entrenamiento.

Ejemplo:
 python tools/diagnose_ckan_memory.py --device cuda --profile 3,3,3 --height 16 --width 16

saved_tensors_hooks mide el volumen de tensores guardados por autograd (NO su pico
real ni memoria única: puede incluir referencias compartidas). Los picos CUDA
son memoria asignada por PyTorch, no el total físico de VRAM.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import KAN.KAN_Conv2d  # noqa: F401,E402  registra nn.KAN_Conv2d
from models.Generator import Generator  # noqa: E402


def mib(n):
    return round(n / 2**20, 3)


def inspect(profile=(3, 3, 3), height=16, width=16, device='cuda',
            projector_type='spline', chunk_pixels=8192,
            projector_chunk_size=256, scale_factor=2, seed=123,
            checkpoint_final=False):
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no disponible')
    torch.manual_seed(seed)
    model = Generator(num_residual_blocks=len(profile), scale_factor=scale_factor,
                      spline_degrees=profile, projector_type=projector_type,
                      chunk_pixels=chunk_pixels,
                      projector_chunk_size=projector_chunk_size,
                      checkpoint_final=checkpoint_final).to(device).train()
    x = torch.randn(1, 3, height, width, device=device, requires_grad=True)
    stats = defaultdict(lambda: {'calls': 0, 'saved_bytes': 0, 'saved_tensors': 0})
    stage = ['unattributed']
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.KAN_Conv2d):
            def pre_hook(mod, args, name=name):
                stage[0] = name
                stats[name]['calls'] += 1
            handles.append(module.register_forward_pre_hook(pre_hook))
    def pack(tensor):
        key = stage[0]
        stats[key]['saved_bytes'] += tensor.numel() * tensor.element_size()
        stats[key]['saved_tensors'] += 1
        return tensor
    def unpack(tensor):
        return tensor
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    def allocated():
        return torch.cuda.memory_allocated(device) if device.type == 'cuda' else None
    def peak():
        return torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    try:
        sync()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        before = allocated()
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            y = model(x)
            loss = y.square().mean()
        sync()
        after_forward, forward_peak = allocated(), peak()
        # Se conserva el pico global durante backward: resetearlo aquí perdería
        # el pico del forward; se registra por separado el pico de backward.
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        loss.backward()
        sync()
        after_backward, backward_peak = allocated(), peak()
        rows = [dict(module=k, **v, saved_mib=mib(v['saved_bytes']))
                for k, v in stats.items()]
        rows.sort(key=lambda r: r['saved_bytes'], reverse=True)
        return {
            'profile': ','.join(map(str, profile)), 'device': str(device),
            'height': height, 'width': width, 'projector_type': projector_type,
            'checkpoint_final': checkpoint_final,
            'parameters': sum(p.numel() for p in model.parameters()),
            'output_shape': list(y.shape),
            'allocated_before_mib': mib(before) if before is not None else None,
            'allocated_after_forward_mib': mib(after_forward) if after_forward is not None else None,
            'peak_forward_mib': mib(forward_peak) if forward_peak is not None else None,
            'allocated_after_backward_mib': mib(after_backward) if after_backward is not None else None,
            'peak_backward_mib': mib(backward_peak) if backward_peak is not None else None,
            'saved_tensor_volume_mib': mib(sum(r['saved_bytes'] for r in rows)),
            'modules': rows,
        }
    finally:
        for handle in handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--profile', default='3,3,3')
    parser.add_argument('--height', type=int, default=16)
    parser.add_argument('--checkpoint-final', action='store_true')
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--projector-type', choices=['spline', 'linear'], default='spline')
    parser.add_argument('--chunk-pixels', type=int, default=8192)
    parser.add_argument('--projector-chunk-size', type=int, default=256)
    parser.add_argument('--output', type=Path, default=Path('benchmark_results/ckan_memory_diagnostic.json'))
    args = parser.parse_args()
    profile = tuple(int(x) for x in args.profile.split(','))
    if not profile or any(d < 1 for d in profile) or min(args.height, args.width, args.chunk_pixels, args.projector_chunk_size) < 1:
        parser.error('Grados y dimensiones deben ser positivos')
    result = inspect(profile=profile, height=args.height, width=args.width,
                     device=args.device, projector_type=args.projector_type,
                     chunk_pixels=args.chunk_pixels,
                     projector_chunk_size=args.projector_chunk_size,
                     checkpoint_final=args.checkpoint_final)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'modules'}, indent=2))
    print('\nTop módulos por volumen de tensores guardados (no pico):')
    for row in result['modules'][:12]:
        print(f"  {row['module']:<42} {row['saved_mib']:>9.2f} MiB  ({row['saved_tensors']} tensores)")
    print('JSON:', args.output)


if __name__ == '__main__':
    main()
