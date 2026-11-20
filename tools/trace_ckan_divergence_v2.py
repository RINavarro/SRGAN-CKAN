"""
SRGAN-CKAN — Etapa 13.3

Trazado de divergencia numérica durante 100 pasos.

Características:
- Dos trayectorias independientes.
- Un modelo activo en CUDA a la vez.
- Mismos parches y checkpoints históricos.
- Comparación de salidas, pérdidas, gradientes y parámetros.
- Comparación de momentos de Adam.
- CSV incremental.
- Validación contra checkpoints finales históricos.

El objetivo es reproducibilidad y análisis numérico,
no benchmarking de velocidad.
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

from train_ckan_early import (
    set_seed,
    find_images,
    load_images,
    make_patch,
    build_model,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("benchmark_results/early_stage12"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("datasets/DIV2K/train_HR"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results/stage13_divergence_v2"),
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--hr-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument(
        "--backend-a",
        choices=("original", "optimized"),
        default="original",
    )
    parser.add_argument(
        "--backend-b",
        choices=("original", "optimized"),
        default="optimized",
    )

    return parser.parse_args()


def snapshot(mapping):
    """Copia tensores a CPU, sin conservar el grafo."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in mapping.items()
    }


def parameter_snapshot(model):
    """
    Captura el estado completo del modelo.

    Incluye:
    - Parámetros entrenables.
    - Buffers registrados.

    Mantiene la misma definición utilizada
    en trace_ckan_divergence.py.
    """
    return snapshot(model.state_dict())


def gradient_snapshot(model):
    return {
        name: (
            None
            if parameter.grad is None
            else parameter.grad.detach().cpu().clone()
        )
        for name, parameter in model.named_parameters()
    }


def adam_snapshot(model, optimizer, field):
    """Extrae momentos Adam identificados por nombre."""
    result = {}

    for name, parameter in model.named_parameters():
        state = optimizer.state.get(parameter, {})

        if field in state:
            result[name] = (
                state[field].detach().cpu().clone()
            )

    return result


def relative_distance(a, b, keys=None):
    """
    Distancia L2 relativa global.

    Denominador:
        max(||a||_2, ||b||_2, 1e-12)
    """
    if keys is None:
        keys = sorted(set(a) | set(b))

    diff_sq = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    max_abs = 0.0

    for key in keys:
        if key not in a or key not in b:
            raise RuntimeError(f"Clave faltante: {key}")

        x, y = a[key], b[key]

        if x is None or y is None:
            if x is None and y is None:
                continue
            raise RuntimeError(
                f"Gradiente ausente en una trayectoria: {key}"
            )

        if x.shape != y.shape:
            raise RuntimeError(
                f"Dimensiones incompatibles: {key}"
            )

        if not x.is_floating_point():
            if not torch.equal(x, y):
                raise RuntimeError(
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

    abs_l2 = math.sqrt(diff_sq)
    denominator = max(
        math.sqrt(norm_a_sq),
        math.sqrt(norm_b_sq),
        1e-12,
    )

    return {
        "relative_l2": abs_l2 / denominator,
        "abs_l2": abs_l2,
        "max_abs": max_abs,
    }


def move_optimizer_state(optimizer, device):
    """Traslada los momentos Adam al dispositivo indicado."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def create_trajectory(backend, args):
    """
    Construye una trayectoria desde el checkpoint
    inicial histórico.
    """
    set_seed(args.seed)

    model_args = SimpleNamespace(
        backend=backend,
        blocks=args.blocks,
        scale=args.scale,
    )

    model = build_model(model_args).cpu().train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    checkpoint_path = (
        args.checkpoint_root / backend / "initial.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["step"] != 0:
        raise RuntimeError(
            f"Checkpoint inicial inválido: {checkpoint_path}"
        )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    return {
        "backend": backend,
        "model": model,
        "optimizer": optimizer,
    }


def run_step(trajectory, lr_cpu, hr_cpu):
    """
    Ejecuta una actualización.

    El modelo y Adam se transfieren a CUDA
    y regresan a CPU al terminar.
    """
    device = torch.device("cuda")

    model = trajectory["model"]
    optimizer = trajectory["optimizer"]

    model.to(device)
    move_optimizer_state(optimizer, device)

    lr = lr_cpu.to(device)
    hr = hr_cpu.to(device)

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
    ):
        prediction = model(lr)
        loss = F.mse_loss(prediction, hr)

    if not torch.isfinite(loss).item():
        raise RuntimeError("Pérdida no finita")

    output = prediction.detach().float().cpu().clone()
    loss_value = float(loss.detach().item())

    loss.backward()

    gradients = gradient_snapshot(model)

    for name, grad in gradients.items():
        if grad is not None and not torch.isfinite(grad).all():
            raise RuntimeError(
                f"Gradiente no finito: {name}"
            )

    optimizer.step()

    # Snapshots posteriores a Adam.
    parameters = parameter_snapshot(model)
    moment1 = adam_snapshot(
        model, optimizer, "exp_avg"
    )
    moment2 = adam_snapshot(
        model, optimizer, "exp_avg_sq"
    )

    # Liberar referencias del grafo antes de descargar.
    del prediction, loss, lr, hr

    model.cpu()
    move_optimizer_state(
        optimizer,
        torch.device("cpu"),
    )

    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    return {
        "loss": loss_value,
        "output": output,
        "gradients": gradients,
        "parameters": parameters,
        "adam_m1": moment1,
        "adam_m2": moment2,
    }


def compare_step(step, a, b):
    output_distance = relative_distance(
        {"output": a["output"]},
        {"output": b["output"]},
    )

    gradient_distance = relative_distance(
        a["gradients"],
        b["gradients"],
    )

    parameter_distance = relative_distance(
        a["parameters"],
        b["parameters"],
    )

    spline_keys = [
        key
        for key in a["parameters"]
        if "spline_weight" in key
    ]

    spline_distance = relative_distance(
        a["parameters"],
        b["parameters"],
        keys=spline_keys,
    )

    adam_m1 = relative_distance(
        a["adam_m1"],
        b["adam_m1"],
    )

    adam_m2 = relative_distance(
        a["adam_m2"],
        b["adam_m2"],
    )

    return {
        "step": step,
        "loss_original": a["loss"],
        "loss_optimized": b["loss"],
        "loss_abs_diff": abs(
            a["loss"] - b["loss"]
        ),
        "output_relative_l2": (
            output_distance["relative_l2"]
        ),
        "output_max_abs": (
            output_distance["max_abs"]
        ),
        "grad_relative_l2": (
            gradient_distance["relative_l2"]
        ),
        "grad_max_abs": gradient_distance["max_abs"],
        "params_relative_l2": (
            parameter_distance["relative_l2"]
        ),
        "params_max_abs": (
            parameter_distance["max_abs"]
        ),
        "spline_relative_l2": (
            spline_distance["relative_l2"]
        ),
        "adam_m1_relative_l2": (
            adam_m1["relative_l2"]
        ),
        "adam_m2_relative_l2": (
            adam_m2["relative_l2"]
        ),
    }


def compare_optimizer_states(current, historical):
    """
    Compara dos optimizer.state_dict() de Adam.

    Comprueba:
      - Identificadores de parámetros.
      - Estructura y valores de param_groups.
      - Claves del estado por parámetro.
      - Momentos exp_avg y exp_avg_sq.
      - Contadores step.
      - Cualquier estado adicional registrado.

    No modifica ninguno de los estados.
    """

    current_groups = current["param_groups"]
    historical_groups = historical["param_groups"]

    groups_exact = current_groups == historical_groups

    current_states = current["state"]
    historical_states = historical["state"]

    current_ids = set(current_states)
    historical_ids = set(historical_states)

    if current_ids != historical_ids:
        raise RuntimeError(
            "Los optimizadores contienen conjuntos "
            "diferentes de identificadores de parámetros."
        )

    moment_fields = ("exp_avg", "exp_avg_sq")

    moment_results = {}
    overall_exact = groups_exact
    steps_exact = True
    additional_exact = True

    for field in moment_fields:
        current_moments = {}
        historical_moments = {}

        for parameter_id in sorted(current_ids):
            a = current_states[parameter_id]
            b = historical_states[parameter_id]

            if (field in a) != (field in b):
                raise RuntimeError(
                    f"Presencia inconsistente de {field} "
                    f"en parámetro {parameter_id}"
                )

            if field in a:
                current_moments[str(parameter_id)] = a[field]
                historical_moments[str(parameter_id)] = b[field]

        distances = relative_distance(
            current_moments,
            historical_moments,
        )

        exact = all(
            torch.equal(
                current_moments[key],
                historical_moments[key],
            )
            for key in current_moments
        )

        moment_results[field] = {
            "exact": exact,
            **distances,
        }

        overall_exact = overall_exact and exact

    for parameter_id in sorted(current_ids):
        a = current_states[parameter_id]
        b = historical_states[parameter_id]

        if set(a) != set(b):
            raise RuntimeError(
                f"Claves de estado diferentes "
                f"en parámetro {parameter_id}"
            )

        for key in a:
            if key in moment_fields:
                continue

            x = a[key]
            y = b[key]

            if isinstance(x, torch.Tensor):
                equal = (
                    isinstance(y, torch.Tensor)
                    and torch.equal(x.cpu(), y.cpu())
                )
            else:
                equal = x == y

            if key == "step":
                steps_exact = steps_exact and equal
            else:
                additional_exact = additional_exact and equal

            overall_exact = overall_exact and equal

    return {
        "exact": overall_exact,
        "param_groups_exact": groups_exact,
        "steps_exact": steps_exact,
        "additional_state_exact": additional_exact,
        "parameter_states": len(current_ids),
        "exp_avg": moment_results["exp_avg"],
        "exp_avg_sq": moment_results["exp_avg_sq"],
    }



def verify_historical_checkpoint(trajectory, args):
    """
    Verifica la reproducción histórica del modelo
    y del estado completo del optimizador Adam.
    """

    backend = trajectory["backend"]

    checkpoint_path = (
        args.checkpoint_root / backend / "final.pt"
    )

    historical = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if historical["step"] != args.steps:
        return {
            "verified": False,
            "reason": (
                "El checkpoint histórico corresponde "
                f"al paso {historical['step']}, "
                f"no al paso {args.steps}"
            ),
        }

    # -------------------------------------------------
    # 1. Verificación del estado del modelo
    # -------------------------------------------------

    current_model = trajectory["model"].state_dict()
    historical_model = historical["model"]

    if set(current_model) != set(historical_model):
        raise RuntimeError(
            f"Claves de modelo incompatibles: {backend}"
        )

    model_distance = relative_distance(
        current_model,
        historical_model,
    )

    model_exact = all(
        torch.equal(
            current_model[key],
            historical_model[key],
        )
        for key in current_model
    )

    # -------------------------------------------------
    # 2. Verificación del optimizador Adam
    # -------------------------------------------------

    current_optimizer = (
        trajectory["optimizer"].state_dict()
    )

    historical_optimizer = historical["optimizer"]

    optimizer_result = compare_optimizer_states(
        current_optimizer,
        historical_optimizer,
    )

    # -------------------------------------------------
    # 3. Resultado consolidado
    # -------------------------------------------------

    return {
        "verified": True,
        "exact": (
            model_exact
            and optimizer_result["exact"]
        ),
        "model": {
            "exact": model_exact,
            **model_distance,
        },
        "optimizer": optimizer_result,
    }



def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible")

    if args.steps < 1:
        raise ValueError("--steps debe ser >= 1")

    if args.hr_size % args.scale:
        raise ValueError(
            "hr_size debe ser divisible entre scale"
        )

    set_seed(args.seed)

    paths = find_images(
        args.data_dir,
        args.max_images,
    )
    images = load_images(
        paths,
        args.hr_size,
    )

    trajectory_a = create_trajectory(
        args.backend_a, args
    )
    trajectory_b = create_trajectory(
        args.backend_b, args
    )

    initial_distance = relative_distance(
        trajectory_a["model"].state_dict(),
        trajectory_b["model"].state_dict(),
    )

    if initial_distance["abs_l2"] != 0:
        raise RuntimeError(
            "Los modelos no tienen parámetros "
            "iniciales idénticos."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    name = (
        f"{args.backend_a}_vs_{args.backend_b}"
        f"_{args.steps}steps"
    )

    csv_path = args.output_dir / f"{name}.csv"
    json_path = args.output_dir / f"{name}.json"

    print("=" * 65)
    print("SRGAN-CKAN — ETAPA 13.3")
    print("=" * 65)
    print("Backend A:", args.backend_a)
    print("Backend B:", args.backend_b)
    print("Pasos:", args.steps)
    print("Distancia inicial:", initial_distance["abs_l2"])

    rows_summary = []
    fields = None

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = None

        for step in range(1, args.steps + 1):
            lr, hr = make_patch(
                images,
                step,
                args.hr_size,
                args.scale,
                args.seed,
            )

            result_a = run_step(
                trajectory_a, lr, hr
            )

            result_b = run_step(
                trajectory_b, lr, hr
            )

            row = compare_step(
                step, result_a, result_b
            )

            if writer is None:
                fields = list(row)
                writer = csv.DictWriter(
                    file,
                    fieldnames=fields,
                )
                writer.writeheader()

            writer.writerow(row)
            file.flush()

            rows_summary.append(row)

            if (
                step == 1
                or step % 10 == 0
                or step == args.steps
            ):
                print(
                    f"step={step:03d} "
                    f"D_theta={row['params_relative_l2']:.8e} "
                    f"D_grad={row['grad_relative_l2']:.8e} "
                    f"D_spline={row['spline_relative_l2']:.8e} "
                    f"D_Adam1={row['adam_m1_relative_l2']:.8e}"
                )

            del result_a, result_b

    verification_a = verify_historical_checkpoint(
        trajectory_a, args
    )
    verification_b = verify_historical_checkpoint(
        trajectory_b, args
    )

    report = {
        "configuration": {
            "backend_a": args.backend_a,
            "backend_b": args.backend_b,
            "steps": args.steps,
            "seed": args.seed,
            "blocks": args.blocks,
            "scale": args.scale,
            "hr_size": args.hr_size,
            "lr": args.lr,
            "precision": "autocast_bf16",
        },
        "initial_distance": initial_distance,
        "historical_verification": {
            args.backend_a: verification_a,
            args.backend_b: verification_b,
        },
        "final": rows_summary[-1],
        "max_gradient_relative_l2": max(
            row["grad_relative_l2"]
            for row in rows_summary
        ),
        "max_output_abs": max(
            row["output_max_abs"]
            for row in rows_summary
        ),
    }

    json_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nVERIFICACIÓN HISTÓRICA")
    print(args.backend_a, verification_a)
    print(args.backend_b, verification_b)

    print("\nResultados:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
