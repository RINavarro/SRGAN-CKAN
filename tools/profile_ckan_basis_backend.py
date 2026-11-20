"""
Etapa 11.3D — Perfilado comparativo de SRGAN-CKAN.

Compara los backends B-spline:
    - original
    - optimized

Mide:
    - Tiempo de CPU y CUDA por operador.
    - Cantidad de llamadas a operadores.
    - Eventos instrumentados con record_function.
    - Número de lanzamientos de kernels CUDA.
    - Memoria CUDA máxima asignada y reservada.

El profiler introduce sobrecarga. Los tiempos aquí obtenidos
NO deben utilizarse como benchmark principal de velocidad.
Para eso se conservan los resultados de la etapa 11.3C.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from pathlib import Path

import torch
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
)


# Permite ejecutar:
# python tools/profile_ckan_basis_backend.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Importante: registra nn.KAN_Conv2d antes de crear Generator.
from KAN.KAN_Conv2d import KAN_Conv2d  # noqa: F401
from models.Generator import Generator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profiler comparativo SRGAN-CKAN"
    )

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--input-size", type=int, default=16)
    parser.add_argument("--chunk-pixels", type=int, default=8192)
    parser.add_argument(
        "--projector-chunk-size",
        type=int,
        default=64,
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results/profile_stage11"),
    )
    parser.add_argument(
        "--export-trace",
        action="store_true",
        help="Exporta trazas Chrome/Perfetto en JSON",
    )

    args = parser.parse_args()

    for name in (
        "blocks",
        "input_size",
        "chunk_pixels",
        "projector_chunk_size",
        "steps",
        "top",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} debe ser >= 1")

    if args.warmup < 0:
        parser.error("--warmup debe ser >= 0")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA no está disponible")

    return args


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_generator(args, backend, device):
    model = Generator(
        num_residual_blocks=args.blocks,
        scale_factor=2,
        norm="none",
        post_activation=True,
        spline_degrees=[3] * args.blocks,
        external_spline_degree=3,
        grid_size=8,
        projector_type="spline",
        basis_backend=backend,
        chunk_pixels=args.chunk_pixels,
        projector_chunk_size=args.projector_chunk_size,
        checkpoint_final=False,
    )

    return model.to(device).train()


def make_inputs(args, device):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + 1000)

    x = torch.empty(
        1, 3, args.input_size, args.input_size,
        dtype=torch.float32,
    )
    x.uniform_(-0.7, 0.7, generator=generator)

    target = torch.empty(
        1, 3, args.input_size * 2, args.input_size * 2,
        dtype=torch.float32,
    )
    target.uniform_(-0.7, 0.7, generator=generator)

    return x.to(device), target.to(device)


def run_step(model, x, target):
    model.zero_grad(set_to_none=True)

    with record_function("STAGE11_GENERATOR_FORWARD"):
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, target)

    with record_function("STAGE11_GENERATOR_BACKWARD"):
        loss.backward()

    return output, loss


def warmup_model(model, x, target, args, device):
    for _ in range(args.warmup):
        run_step(model, x, target)

    synchronize(device)
    model.zero_grad(set_to_none=True)


def get_event_stats(event):
    """
    Extrae estadísticas de un evento agregado por key_averages.

    self_device_time_total corresponde al tiempo propio del
    dispositivo, si la versión de PyTorch lo proporciona.
    """
    return {
        "name": event.key,
        "count": int(event.count),
        "self_cpu_time_us": float(event.self_cpu_time_total),
        "cpu_time_us": float(event.cpu_time_total),
        "self_device_time_us": float(
            getattr(event, "self_device_time_total", 0.0)
        ),
        "device_time_us": float(
            getattr(event, "device_time_total", 0.0)
        ),
        "self_cpu_memory_bytes": int(
            getattr(event, "self_cpu_memory_usage", 0)
        ),
        "self_device_memory_bytes": int(
            getattr(event, "self_device_memory_usage", 0)
        ),
    }


def profile_backend(args, backend, reference_state, x, target, device):
    print(f"\n{'=' * 72}")
    print(f"Perfilando backend: {backend}")
    print(f"{'=' * 72}")

    # Construimos un único generador en GPU por ejecución.
    model = build_generator(args, backend, device)

    model.load_state_dict(reference_state, strict=True)

    warmup_model(model, x, target, args, device)

    synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    activities = [ProfilerActivity.CPU]

    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=activities,
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
        with_flops=False,
    ) as prof:

        for step in range(args.steps):
            with record_function("STAGE11_TRAIN_STEP"):
                run_step(model, x, target)

            synchronize(device)

    synchronize(device)

    peak_allocated = 0
    peak_reserved = 0

    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)

    events = [
        get_event_stats(event)
        for event in prof.key_averages()
    ]

    events.sort(
        key=lambda item: (
            item["self_device_time_us"]
            if device.type == "cuda"
            else item["self_cpu_time_us"]
        ),
        reverse=True,
    )

    print(
        prof.key_averages().table(
            sort_by=(
                "self_cuda_time_total"
                if device.type == "cuda"
                else "self_cpu_time_total"
            ),
            row_limit=args.top,
        )
    )

    if args.export_trace:
        trace_path = args.output_dir / f"trace_{backend}.json"
        prof.export_chrome_trace(str(trace_path))
        print(f"Traza exportada: {trace_path}")

    # Los nombres exactos de kernels dependen de CUDA/PyTorch.
    # Este conteo se obtiene de los eventos crudos.
    raw_events = prof.events()

    cuda_kernel_count = sum(
        1
        for event in raw_events
        if getattr(event, "device_type", None) is not None
        and "CUDA" in str(event.device_type).upper()
    )

    interesting_ops = (
        "aten::div",
        "aten::mul",
        "aten::where",
        "aten::add",
        "aten::sub",
        "aten::einsum",
        "aten::bmm",
        "aten::mm",
        "aten::matmul",
        "aten::cat",
        "aten::split",
        "aten::unfold",
        "aten::im2col",
    )

    selected = [
        event
        for event in events
        if (
            event["name"] in interesting_ops
            or "BSPLINE" in event["name"].upper()
            or "SPLINE_PROJECTION" in event["name"].upper()
            or "BASE_PROJECTION" in event["name"].upper()
            or event["name"].startswith("STAGE11_")
        )
    ]

    print("\nOperaciones y regiones seleccionadas:")

    for event in selected:
        print(
            f"{event['name']:<38} "
            f"count={event['count']:<7} "
            f"CPU_self={event['self_cpu_time_us'] / 1000:.3f} ms "
            f"Device_self={event['self_device_time_us'] / 1000:.3f} ms"
        )

    result = {
        "backend": backend,
        "steps": args.steps,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "cuda_kernel_events": cuda_kernel_count,
        "events": events,
        "selected_events": selected,
    }

    del model, prof, raw_events

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def save_results(args, results, device):
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = (
        args.output_dir / "profile_ckan_basis_backend.csv"
    )
    json_path = (
        args.output_dir / "profile_ckan_basis_backend.json"
    )

    fields = [
        "backend",
        "name",
        "count",
        "self_cpu_time_us",
        "cpu_time_us",
        "self_device_time_us",
        "device_time_us",
        "self_cpu_memory_bytes",
        "self_device_memory_bytes",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for result in results:
            for event in result["events"]:
                writer.writerow({
                    "backend": result["backend"],
                    **event,
                })

    payload = {
        "stage": "11.3D",
        "description": "Comparative CKAN basis backend profiler",
        "config": {
            "device": str(device),
            "blocks": args.blocks,
            "input_size": args.input_size,
            "chunk_pixels": args.chunk_pixels,
            "projector_chunk_size": args.projector_chunk_size,
            "warmup": args.warmup,
            "steps": args.steps,
            "seed": args.seed,
            "top": args.top,
            "export_trace": args.export_trace,
        },
        "environment": {
            "torch": torch.__version__,
            "gpu": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
        },
        "results": results,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("\nArchivos generados:")
    print(f"  CSV:  {csv_path}")
    print(f"  JSON: {json_path}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    torch.manual_seed(args.seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    x, target = make_inputs(args, device)

    # Se genera el estado de referencia en CPU para evitar
    # conservar simultáneamente dos modelos en GPU.
    torch.manual_seed(args.seed)

    reference = build_generator(
        args,
        backend="original",
        device=torch.device("cpu"),
    )

    reference_state = {
        name: tensor.detach().clone()
        for name, tensor in reference.state_dict().items()
    }

    del reference
    gc.collect()

    results = []

    for backend in ("original", "optimized"):
        result = profile_backend(
            args,
            backend,
            reference_state,
            x,
            target,
            device,
        )
        results.append(result)

    save_results(args, results, device)

    print("\nResumen:")
    for result in results:
        print(
            f"  {result['backend']:<10} "
            f"kernel_events={result['cuda_kernel_events']:<8} "
            f"peak_allocated="
            f"{result['peak_allocated_bytes'] / (1024 ** 3):.3f} GiB"
        )

    print("\nPerfilado completado.")


if __name__ == "__main__":
    main()
