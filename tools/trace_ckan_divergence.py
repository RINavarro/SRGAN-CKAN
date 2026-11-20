"""
SRGAN-CKAN — Etapa 13.2
Análisis de divergencia numérica durante entrenamiento.

Experimentos:
    original  vs original
    optimized vs optimized
    original  vs optimized

Cada trayectoria se ejecuta por separado en GPU.

Se registran:
    - Diferencia de salidas antes de cada actualización.
    - Diferencia de pérdidas.
    - Distancia relativa entre gradientes.
    - Distancia relativa entre parámetros antes y después de Adam.
    - Distancia relativa entre parámetros spline.
    - Normas de actualización.

Reutiliza las funciones de train_ckan_early.py.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from train_ckan_early import (  # noqa: E402
    set_seed,
    find_images,
    load_images,
    make_patch,
    build_model,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("datasets/DIV2K/train_HR"),
    )

    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("benchmark_results/early_stage12"),
    )

    parser.add_argument(
        "--backend-a",
        choices=("original", "optimized"),
        required=True,
    )

    parser.add_argument(
        "--backend-b",
        choices=("original", "optimized"),
        required=True,
    )

    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--hr-size", type=int, default=32)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results/stage13_divergence"),
    )

    return parser.parse_args()


def cpu_snapshot(mapping):
    return {
        key: value.detach().cpu().clone()
        for key, value in mapping.items()
    }


def gradient_snapshot(model):
    return {
        name: (
            None if parameter.grad is None
            else parameter.grad.detach().cpu().clone()
        )
        for name, parameter in model.named_parameters()
    }


def distance(a, b, keys=None):
    """
    Calcula distancia L2 relativa global.

    Acumula en float64 para reducir errores
    numéricos en las estadísticas.
    """
    if keys is None:
        keys = sorted(set(a) | set(b))

    diff_sq = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    max_abs = 0.0

    for key in keys:
        if key not in a or key not in b:
            raise ValueError(f"Clave ausente: {key}")

        x = a[key]
        y = b[key]

        if x is None or y is None:
            if x is None and y is None:
                continue
            raise ValueError(f"Gradiente ausente: {key}")

        if x.shape != y.shape:
            raise ValueError(f"Forma incompatible: {key}")

        if not x.is_floating_point():
            if not torch.equal(x, y):
                raise ValueError(
                    f"Buffer no flotante diferente: {key}"
                )
            continue

        x = x.double()
        y = y.double()

        delta = x - y

        diff_sq += delta.square().sum().item()
        norm_a_sq += x.square().sum().item()
        norm_b_sq += y.square().sum().item()

        if delta.numel():
            max_abs = max(
                max_abs,
                delta.abs().max().item(),
            )

    diff_l2 = math.sqrt(diff_sq)
    norm_a = math.sqrt(norm_a_sq)
    norm_b = math.sqrt(norm_b_sq)

    return {
        "abs_l2": diff_l2,
        "relative_l2": (
            diff_l2 / max(norm_a, norm_b, 1e-12)
        ),
        "max_abs": max_abs,
    }


def run_trajectory(backend, args, images):
    """
    Ejecuta una trayectoria completa.

    Solo mantiene un generador en GPU.
    Conserva snapshots en CPU para comparar
    posteriormente las dos trayectorias.
    """
    device = torch.device("cuda")

    set_seed(args.seed)

    model_args = SimpleNamespace(
        backend=backend,
        blocks=args.blocks,
        scale=args.scale,
    )

    model = build_model(model_args).to(device).train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    initial_path = (
        args.checkpoint_root
        / backend
        / "initial.pt"
    )

    checkpoint = torch.load(
        initial_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["step"] != 0:
        raise ValueError(
            f"Checkpoint no inicial: {initial_path}"
        )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    print(f"\nTrayectoria: {backend}")
    print(f"Checkpoint: {initial_path}")

    records = []

    initial_state = cpu_snapshot(model.state_dict())

    for step in range(1, args.steps + 1):
        lr, hr = make_patch(
            images,
            step=step,
            hr_size=args.hr_size,
            scale=args.scale,
            seed=args.seed,
        )

        lr = lr.to(device)
        hr = hr.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            sr = model(lr)
            loss = F.mse_loss(sr, hr)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Pérdida no finita: {backend}, paso {step}"
            )

        output = sr.detach().float().cpu().clone()
        loss_value = loss.detach().item()

        loss.backward()

        gradients = gradient_snapshot(model)

        for name, grad in gradients.items():
            if grad is not None and not torch.isfinite(grad).all():
                raise RuntimeError(
                    f"Gradiente no finito: {name}"
                )

        before = cpu_snapshot(model.state_dict())

        optimizer.step()

        after = cpu_snapshot(model.state_dict())

        update = distance(before, after)

        records.append({
            "step": step,
            "loss": loss_value,
            "output": output,
            "gradients": gradients,
            "parameters_before": before,
            "parameters_after": after,
            "update_l2": update["abs_l2"],
        })

        print(
            f"[{backend}] "
            f"step={step:03d} "
            f"loss={loss_value:.8f} "
            f"update_l2={update['abs_l2']:.8e}"
        )

        del lr, hr, sr, loss

    del model, optimizer
    torch.cuda.empty_cache()

    return {
        "backend": backend,
        "initial_state": initial_state,
        "records": records,
    }


def compare_trajectories(a, b):
    initial = distance(
        a["initial_state"],
        b["initial_state"],
    )

    if initial["abs_l2"] != 0.0:
        raise RuntimeError(
            "Las trayectorias no comenzaron "
            "con parámetros idénticos."
        )

    rows = []

    for ra, rb in zip(a["records"], b["records"]):
        if ra["step"] != rb["step"]:
            raise RuntimeError(
                "Pasos incompatibles entre trayectorias."
            )

        before = distance(
            ra["parameters_before"],
            rb["parameters_before"],
        )

        after = distance(
            ra["parameters_after"],
            rb["parameters_after"],
        )

        gradients = distance(
            ra["gradients"],
            rb["gradients"],
        )

        spline_keys = [
            key
            for key in ra["parameters_after"]
            if "spline_weight" in key
        ]

        spline = distance(
            ra["parameters_after"],
            rb["parameters_after"],
            keys=spline_keys,
        )

        output_diff = (
            ra["output"].double()
            - rb["output"].double()
        )

        rows.append({
            "step": ra["step"],
            "loss_a": ra["loss"],
            "loss_b": rb["loss"],
            "loss_abs_diff": abs(
                ra["loss"] - rb["loss"]
            ),
            "output_max_abs": (
                output_diff.abs().max().item()
            ),
            "output_rmse": (
                output_diff.square().mean().sqrt().item()
            ),
            "grad_relative_l2": gradients["relative_l2"],
            "grad_max_abs": gradients["max_abs"],
            "params_before_relative_l2": (
                before["relative_l2"]
            ),
            "params_after_relative_l2": (
                after["relative_l2"]
            ),
            "params_after_max_abs": after["max_abs"],
            "spline_after_relative_l2": (
                spline["relative_l2"]
            ),
            "update_l2_a": ra["update_l2"],
            "update_l2_b": rb["update_l2"],
        })

    return initial, rows


def save_results(args, initial, rows):
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    name = f"{args.backend_a}_vs_{args.backend_b}"

    csv_path = args.output_dir / f"{name}.csv"
    json_path = args.output_dir / f"{name}.json"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    report = {
        "backend_a": args.backend_a,
        "backend_b": args.backend_b,
        "steps": args.steps,
        "seed": args.seed,
        "hr_size": args.hr_size,
        "scale": args.scale,
        "blocks": args.blocks,
        "checkpoint_final": True,
        "chunk_pixels": 8192,
        "projector_chunk_size": 64,
        "initial_distance": initial,
        "final_parameter_relative_l2": (
            rows[-1]["params_after_relative_l2"]
        ),
        "final_parameter_max_abs": (
            rows[-1]["params_after_max_abs"]
        ),
        "max_output_difference": max(
            row["output_max_abs"] for row in rows
        ),
        "max_gradient_relative_l2": max(
            row["grad_relative_l2"] for row in rows
        ),
    }

    json_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return csv_path, json_path


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible")

    if args.steps < 1:
        raise ValueError("--steps debe ser >= 1")

    if args.hr_size % args.scale != 0:
        raise ValueError(
            "hr_size debe ser divisible entre scale"
        )

    paths = find_images(
        args.data_dir,
        args.max_images,
    )

    images = load_images(
        paths,
        args.hr_size,
    )

    print("=" * 65)
    print("SRGAN-CKAN — ETAPA 13.2")
    print("=" * 65)

    print("Backend A:", args.backend_a)
    print("Backend B:", args.backend_b)
    print("Pasos:", args.steps)
    print("Imágenes:", len(images))
    print("Precisión: BF16 autocast")

    trajectory_a = run_trajectory(
        args.backend_a,
        args,
        images,
    )

    trajectory_b = run_trajectory(
        args.backend_b,
        args,
        images,
    )

    initial, rows = compare_trajectories(
        trajectory_a,
        trajectory_b,
    )

    csv_path, json_path = save_results(
        args,
        initial,
        rows,
    )

    print("\n" + "=" * 65)
    print("RESULTADOS")
    print("=" * 65)

    print(
        "Distancia inicial:",
        initial["relative_l2"],
    )

    print(
        "Distancia final de parámetros:",
        f"{rows[-1]['params_after_relative_l2']:.10e}",
    )

    print(
        "Diferencia máxima de salida:",
        f"{max(r['output_max_abs'] for r in rows):.10e}",
    )

    print(
        "Distancia máxima de gradientes:",
        f"{max(r['grad_relative_l2'] for r in rows):.10e}",
    )

    print("\nResultados:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()

