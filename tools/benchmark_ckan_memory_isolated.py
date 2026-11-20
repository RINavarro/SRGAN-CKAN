
#!/usr/bin/env python3
"""
Etapa 11.3E — Memoria CUDA aislada por backend.

Ejecutar cada backend en un proceso Python independiente.

No utilizar ambos backends en un mismo proceso para comparar
picos absolutos de memoria.
"""

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from KAN.KAN_Conv2d import KAN_Conv2d  # noqa: F401
from models.Generator import Generator


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        required=True,
        choices=["original", "optimized"],
    )
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--input-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results/memory_stage11"),
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA no disponible")

    if args.blocks < 1 or args.input_size < 1:
        parser.error("blocks e input-size deben ser positivos")

    if args.warmup < 0 or args.steps < 1:
        parser.error("warmup >= 0 y steps >= 1")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda")

    model = Generator(
        num_residual_blocks=args.blocks,
        scale_factor=2,
        norm="none",
        post_activation=True,
        spline_degrees=[3] * args.blocks,
        external_spline_degree=3,
        grid_size=8,
        projector_type="spline",
        basis_backend=args.backend,
        chunk_pixels=8192,
        projector_chunk_size=64,
        checkpoint_final=False,
    ).to(device).train()

    x = torch.empty(
        1, 3, args.input_size, args.input_size,
        device=device,
    ).uniform_(-0.7, 0.7)

    target = torch.empty(
        1, 3, args.input_size * 2, args.input_size * 2,
        device=device,
    ).uniform_(-0.7, 0.7)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
    )

    def train_step():
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            output = model(x)
            loss = torch.nn.functional.mse_loss(
                output,
                target,
            )

        if not torch.isfinite(loss):
            raise RuntimeError("Pérdida no finita")

        loss.backward()

        optimizer.step()

        return loss.detach().item()

    # Warmup incluye inicialización de estados Adam.
    for _ in range(args.warmup):
        train_step()

    torch.cuda.synchronize()

    # Conservamos las asignaciones residentes.
    torch.cuda.reset_peak_memory_stats(device)

    losses = []

    for _ in range(args.steps):
        losses.append(train_step())

    torch.cuda.synchronize()

    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)

    result = {
        "stage": "11.3E",
        "backend": args.backend,
        "precision": "autocast_bf16",
        "optimizer": "Adam",
        "config": {
            "blocks": args.blocks,
            "input_size": args.input_size,
            "warmup": args.warmup,
            "steps": args.steps,
            "seed": args.seed,
        },
        "environment": {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device),
        },
        "memory": {
            "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": reserved,
            "peak_allocated_gib": allocated / 1024**3,
            "peak_reserved_gib": reserved / 1024**3,
        },
        "loss_first": losses[0],
        "loss_last": losses[-1],
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        args.output_dir /
        f"memory_{args.backend}.json"
    )

    output_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))
    print(f"\nResultado guardado: {output_path}")


if __name__ == "__main__":
    main()
