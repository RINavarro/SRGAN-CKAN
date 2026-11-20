"""
SRGAN-CKAN — Etapa 13.2
Auditoría de configuraciones y estados de optimización.

Solo lectura. No construye modelos ni ejecuta CUDA.
"""

import argparse
import json
from pathlib import Path

import torch


BACKENDS = ("original", "optimized")
PHASES = ("initial", "final")


def load_checkpoint(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


def describe(value):
    """Descripción compacta de valores almacenados."""
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "finite": (
                bool(torch.isfinite(value).all())
                if value.is_floating_point()
                else True
            ),
        }

    if isinstance(value, dict):
        return {
            str(k): describe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [describe(v) for v in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return f"<{type(value).__name__}>"


def find_optimizer(checkpoint):
    for key in (
        "optimizer_state_dict",
        "optimizer",
        "optimizer_state",
    ):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            if "state" in value and "param_groups" in value:
                return key, value

    return None, None


def equal_nested(a, b):
    """Compara recursivamente estructuras con tensores."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.equal(a, b)

    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(equal_nested(a[k], b[k]) for k in a)

    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            equal_nested(x, y) for x, y in zip(a, b)
        )

    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return False

    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def config_differences(a, b, prefix=""):
    differences = []
    keys = sorted(set(a) | set(b))

    for key in keys:
        name = f"{prefix}.{key}" if prefix else str(key)

        if key not in a or key not in b:
            differences.append({
                "field": name,
                "original": a.get(key, "<missing>"),
                "optimized": b.get(key, "<missing>"),
            })
            continue

        va, vb = a[key], b[key]

        if isinstance(va, dict) and isinstance(vb, dict):
            differences.extend(config_differences(va, vb, name))
        elif not equal_nested(va, vb):
            differences.append({
                "field": name,
                "original": describe(va),
                "optimized": describe(vb),
            })

    return differences


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("benchmark_results/early_stage12"),
    )

    args = parser.parse_args()

    checkpoints = {}
    configs = {}

    print("\n=== CONFIGURACIONES ===")

    for backend in BACKENDS:
        directory = args.root / backend
        config_path = directory / "config.json"

        if config_path.exists():
            configs[backend] = json.loads(
                config_path.read_text(encoding="utf-8")
            )
        else:
            configs[backend] = {}
            print(f"ADVERTENCIA: falta {config_path}")

    differences = config_differences(
        configs["original"],
        configs["optimized"],
    )

    print("\nDiferencias de configuración:")
    if differences:
        for item in differences:
            print(
                f"  {item['field']}: "
                f"{item['original']} -> {item['optimized']}"
            )
    else:
        print("  Ninguna en los campos registrados.")

    print("\n=== CHECKPOINTS ===")

    for backend in BACKENDS:
        checkpoints[backend] = {}

        for phase in PHASES:
            path = args.root / backend / f"{phase}.pt"
            checkpoint = load_checkpoint(path)

            checkpoints[backend][phase] = checkpoint

            print(f"\n[{backend}/{phase}]")
            print("Claves:", list(checkpoint.keys()))

            for key in ("step", "epoch", "global_step"):
                if key in checkpoint:
                    print(f"{key}: {checkpoint[key]}")

            optimizer_key, optimizer = find_optimizer(checkpoint)

            if optimizer is None:
                print("Estado Adam: no identificado")
            else:
                print("Estado Adam en:", optimizer_key)
                print(
                    "Entradas de estado:",
                    len(optimizer["state"]),
                )
                print(
                    "Grupos de parámetros:",
                    len(optimizer["param_groups"]),
                )

    print("\n=== COMPARACIÓN DE ADAM ===")

    for phase in PHASES:
        ckpt_a = checkpoints["original"][phase]
        ckpt_b = checkpoints["optimized"][phase]

        _, opt_a = find_optimizer(ckpt_a)
        _, opt_b = find_optimizer(ckpt_b)

        print(f"\n[{phase}]")

        if opt_a is None or opt_b is None:
            print("No es posible comparar ambos estados Adam.")
            continue

        print(
            "Estado completo idéntico:",
            equal_nested(opt_a, opt_b),
        )

        print(
            "Grupos idénticos:",
            equal_nested(
                opt_a["param_groups"],
                opt_b["param_groups"],
            ),
        )

        print(
            "Momentos/estados idénticos:",
            equal_nested(
                opt_a["state"],
                opt_b["state"],
            ),
        )

    print("\n=== OBSERVACIONES ===")
    print(
        "Una configuración idéntica solo garantiza igualdad "
        "de los campos registrados."
    )
    print(
        "Revisar por separado parámetros de implementación "
        "no incluidos en config.json."
    )


if __name__ == "__main__":
    main()
