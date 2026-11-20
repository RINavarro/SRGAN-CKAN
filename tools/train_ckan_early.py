"""
Etapa 12 — Entrenamiento temprano SRResNet-CKAN.

Compara los backends original y optimized con:
- Pesos iniciales idénticos.
- Misma secuencia determinista de parches DIV2K.
- Adam, MSE y autocast BF16.
- Registro CSV por paso.
- Checkpoints inicial y final.

Ejecutar cada backend en un proceso independiente.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from KAN.KAN_Conv2d import KAN_Conv2d  # noqa: F401
from models.Generator import Generator


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=["original", "optimized"],
        required=True,
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--hr-size", type=int, default=64)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results/early_stage12"),
    )

    args = parser.parse_args()

    if args.steps < 1 or args.blocks < 1:
        parser.error("steps y blocks deben ser positivos")
    if args.hr_size < 16 or args.hr_size % args.scale:
        parser.error("hr-size debe ser >= 16 y divisible por scale")
    if args.scale not in (2, 4, 8):
        parser.error("scale debe ser 2, 4 u 8")
    if args.lr <= 0 or args.max_images < 1:
        parser.error("lr y max-images deben ser positivos")
    if args.log_every < 1:
        parser.error("log-every debe ser positivo")
    if not torch.cuda.is_available():
        parser.error("Este experimento requiere CUDA")
    if not torch.cuda.is_bf16_supported():
        parser.error("Esta GPU no soporta BF16")

    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Mejora reproducibilidad, aunque puede afectar el rendimiento.
    torch.backends.cudnn.benchmark = False


def find_images(directory, limit):
    paths = sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not paths:
        raise RuntimeError(
            f"No se encontraron imágenes en {directory}"
        )

    return paths[:limit]


def load_images(paths, hr_size):
    images = []

    for path in paths:
        with Image.open(path) as im:
            im = im.convert("RGB")
            if min(im.size) < hr_size:
                raise ValueError(
                    f"Imagen demasiado pequeña: {path}"
                )
            images.append(np.asarray(im, dtype=np.uint8).copy())

    return images


def make_patch(images, step, hr_size, scale, seed):
    """
    Mismo parche para ambos backends en el mismo paso.

    El generador aleatorio depende exclusivamente de
    seed y step, no del estado global del entrenamiento.
    """
    rng = np.random.default_rng(seed + step)

    image = images[step % len(images)]
    height, width, _ = image.shape

    top = int(rng.integers(0, height - hr_size + 1))
    left = int(rng.integers(0, width - hr_size + 1))

    patch = image[
        top:top + hr_size,
        left:left + hr_size,
    ]

    hr = (
        torch.from_numpy(patch.copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .div(255.0)
    )

    # Convención del generador: salida Tanh en [-1, 1].
    hr = hr.mul(2.0).sub(1.0)

    lr = F.interpolate(
        hr,
        size=(hr_size // scale, hr_size // scale),
        mode="bicubic",
        align_corners=False,
    )

    # Evita overshoot bicúbico fuera del rango normalizado.
    lr = lr.clamp(-1.0, 1.0)

    return lr, hr


def build_model(args):
    return Generator(
        num_residual_blocks=args.blocks,
        scale_factor=args.scale,
        norm="none",
        post_activation=True,
        spline_degrees=[3] * args.blocks,
        external_spline_degree=3,
        grid_size=8,
        projector_type="spline",
        basis_backend=args.backend,
        chunk_pixels=8192,
        projector_chunk_size=64,
        checkpoint_final=True,
    )


def gradient_norm(model):
    total = 0.0

    for parameter in model.parameters():
        if parameter.grad is None:
            continue

        grad = parameter.grad.detach()

        if not torch.isfinite(grad).all():
            raise RuntimeError("Gradiente no finito")

        total += grad.double().square().sum().item()

    return total ** 0.5


def save_checkpoint(path, model, optimizer, step, args):
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": {
                "backend": args.backend,
                "blocks": args.blocks,
                "scale": args.scale,
                "hr_size": args.hr_size,
                "lr": args.lr,
                "seed": args.seed,
            },
        },
        path,
    )


def main():
    args = parse_args()
    set_seed(args.seed)

    paths = find_images(args.data_dir, args.max_images)
    images = load_images(paths, args.hr_size)

    device = torch.device("cuda")

    # Construcción reproducible para ambos backends.
    set_seed(args.seed)
    model = build_model(args).to(device).train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    run_dir = args.output_dir / args.backend
    run_dir.mkdir(parents=True, exist_ok=True)

    save_checkpoint(
        run_dir / "initial.pt",
        model,
        optimizer,
        0,
        args,
    )

    metadata = {
        "backend": args.backend,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "steps": args.steps,
        "seed": args.seed,
        "blocks": args.blocks,
        "scale": args.scale,
        "hr_size": args.hr_size,
        "lr": args.lr,
        "image_paths": [str(p) for p in paths],
        "loss": "MSE",
        "precision": "autocast_bf16",
    }

    (run_dir / "config.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    csv_path = run_dir / "training.csv"

    fields = [
        "step",
        "loss",
        "grad_norm",
        "step_ms",
        "peak_allocated_mib",
    ]

    print(f"Backend: {args.backend}")
    print(f"Imágenes: {len(images)}")
    print(f"Pasos: {args.steps}")
    print(f"Salida: {run_dir}")

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for step in range(1, args.steps + 1):
            lr_image, hr_image = make_patch(
                images,
                step,
                args.hr_size,
                args.scale,
                args.seed,
            )

            lr_image = lr_image.to(device)
            hr_image = hr_image.to(device)

            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                prediction = model(lr_image)
                loss = F.mse_loss(prediction, hr_image)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Pérdida no finita en paso {step}"
                )

            loss.backward()

            norm = gradient_norm(model)

            optimizer.step()

            torch.cuda.synchronize()
            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000.0

            memory_mib = (
                torch.cuda.max_memory_allocated(device)
                / 1024**2
            )

            row = {
                "step": step,
                "loss": loss.item(),
                "grad_norm": norm,
                "step_ms": elapsed_ms,
                "peak_allocated_mib": memory_mib,
            }

            writer.writerow(row)
            file.flush()

            if (
                step == 1
                or step % args.log_every == 0
                or step == args.steps
            ):
                print(
                    f"[{args.backend}] "
                    f"step={step:03d} "
                    f"loss={row['loss']:.6f} "
                    f"grad={norm:.5f} "
                    f"time={elapsed_ms:.2f} ms "
                    f"VRAM={memory_mib:.1f} MiB",
                    flush=True,
                )

    save_checkpoint(
        run_dir / "final.pt",
        model,
        optimizer,
        args.steps,
        args,
    )

    print(f"\nEntrenamiento finalizado: {run_dir}")


if __name__ == "__main__":
    main()
