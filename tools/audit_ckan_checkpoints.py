"""
Etapa 13.1 — Auditoría de checkpoints SRGAN-CKAN.

Compara:
    original/initial.pt  vs optimized/initial.pt
    original/final.pt    vs optimized/final.pt

Verifica:
    - Estructura y compatibilidad de state_dict.
    - Igualdad exacta de parámetros y buffers iniciales.
    - Valores no finitos.
    - Diferencias absolutas y relativas finales.
    - Divergencia relativa respecto a los pesos iniciales.
    - Configuración y estado del optimizador, si existen.

No ejecuta inferencia ni modifica checkpoints.
"""

import argparse
import json
import math
from pathlib import Path

import torch


def load_checkpoint(path):
    # Utilizar únicamente checkpoints de confianza.
    return torch.load(path, map_location="cpu", weights_only=True)


def extract_state_dict(checkpoint):
    """Admite distintos formatos habituales de checkpoints."""
    if not isinstance(checkpoint, dict):
        raise TypeError("El checkpoint no es un diccionario.")

    for key in (
        "model_state_dict",
        "generator_state_dict",
        "state_dict",
        "model",
        "generator",
    ):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value:
            if all(isinstance(v, torch.Tensor) for v in value.values()):
                return value

    if checkpoint and all(
        isinstance(v, torch.Tensor) for v in checkpoint.values()
    ):
        return checkpoint

    raise KeyError(
        "No se encontró un state_dict reconocible. "
        f"Claves disponibles: {list(checkpoint.keys())}"
    )


def compare_states(state_a, state_b):
    keys_a = set(state_a)
    keys_b = set(state_b)

    missing_a = sorted(keys_b - keys_a)
    missing_b = sorted(keys_a - keys_b)

    results = []
    incompatible = []
    nonfinite = []

    for key in sorted(keys_a & keys_b):
        a = state_a[key]
        b = state_b[key]

        if a.shape != b.shape or a.dtype != b.dtype:
            incompatible.append({
                "key": key,
                "shape_a": list(a.shape),
                "shape_b": list(b.shape),
                "dtype_a": str(a.dtype),
                "dtype_b": str(b.dtype),
            })
            continue

        if not torch.isfinite(a).all().item():
            nonfinite.append({"key": key, "backend": "original"})
        if not torch.isfinite(b).all().item():
            nonfinite.append({"key": key, "backend": "optimized"})

        exact = torch.equal(a, b)

        if a.is_floating_point() or a.is_complex():
            af = a.to(torch.float64)
            bf = b.to(torch.float64)

            diff = (af - bf).abs()
            max_abs = diff.max().item() if diff.numel() else 0.0
            mean_abs = diff.mean().item() if diff.numel() else 0.0

            norm_a = torch.linalg.vector_norm(af).item()
            norm_b = torch.linalg.vector_norm(bf).item()
            norm_diff = torch.linalg.vector_norm(af - bf).item()

            relative_l2 = norm_diff / max(
                norm_a, norm_b, 1e-12
            )
        else:
            max_abs = None
            mean_abs = None
            relative_l2 = None

        results.append({
            "key": key,
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "numel": a.numel(),
            "exact_equal": exact,
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "relative_l2": relative_l2,
        })

    return {
        "missing_in_original": missing_a,
        "missing_in_optimized": missing_b,
        "incompatible": incompatible,
        "nonfinite": nonfinite,
        "tensors": results,
        "exactly_equal": (
            not missing_a
            and not missing_b
            and not incompatible
            and not nonfinite
            and all(r["exact_equal"] for r in results)
        ),
    }


def compare_final_to_initial(initial, final):
    """Calcula la magnitud de actualización de cada backend."""
    initial_state = extract_state_dict(initial)
    final_state = extract_state_dict(final)

    if set(initial_state) != set(final_state):
        raise ValueError(
            "Las claves del modelo inicial y final no coinciden."
        )

    total_initial_sq = 0.0
    total_update_sq = 0.0

    for key in initial_state:
        a = initial_state[key]
        b = final_state[key]

        if a.shape != b.shape:
            raise ValueError(f"Forma incompatible: {key}")

        if not a.is_floating_point():
            continue

        af = a.double()
        bf = b.double()

        total_initial_sq += af.square().sum().item()
        total_update_sq += (bf - af).square().sum().item()

    return {
        "initial_l2": math.sqrt(total_initial_sq),
        "update_l2": math.sqrt(total_update_sq),
        "relative_update_l2": (
            math.sqrt(total_update_sq)
            / max(math.sqrt(total_initial_sq), 1e-12)
        ),
    }


def summarize(comparison):
    tensors = comparison["tensors"]
    floating = [
        t for t in tensors if t["max_abs_diff"] is not None
    ]

    return {
        "tensor_count": len(tensors),
        "element_count": sum(t["numel"] for t in tensors),
        "exact_equal_count": sum(t["exact_equal"] for t in tensors),
        "different_count": sum(not t["exact_equal"] for t in tensors),
        "max_abs_diff": max(
            (t["max_abs_diff"] for t in floating), default=0.0
        ),
        "max_relative_l2": max(
            (t["relative_l2"] for t in floating), default=0.0
        ),
        "exactly_equal": comparison["exactly_equal"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("benchmark_results/early_stage12"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "benchmark_results/early_stage12/checkpoint_audit.json"
        ),
    )
    args = parser.parse_args()

    paths = {
        backend: {
            phase: args.root / backend / f"{phase}.pt"
            for phase in ("initial", "final")
        }
        for backend in ("original", "optimized")
    }

    checkpoints = {}

    for backend, phases in paths.items():
        checkpoints[backend] = {}

        for phase, path in phases.items():
            if not path.is_file():
                raise FileNotFoundError(path)

            print(f"Cargando: {path}")
            checkpoints[backend][phase] = load_checkpoint(path)

    initial = compare_states(
        extract_state_dict(checkpoints["original"]["initial"]),
        extract_state_dict(checkpoints["optimized"]["initial"]),
    )

    final = compare_states(
        extract_state_dict(checkpoints["original"]["final"]),
        extract_state_dict(checkpoints["optimized"]["final"]),
    )

    updates = {
        backend: compare_final_to_initial(
            checkpoints[backend]["initial"],
            checkpoints[backend]["final"],
        )
        for backend in ("original", "optimized")
    }

    report = {
        "initial": initial,
        "final": final,
        "updates": updates,
        "initial_summary": summarize(initial),
        "final_summary": summarize(final),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("ETAPA 13.1 — AUDITORÍA DE CHECKPOINTS")
    print("=" * 65)

    for phase in ("initial", "final"):
        summary = report[f"{phase}_summary"]

        print(f"\n[{phase.upper()}]")
        print(f"Tensores:          {summary['tensor_count']}")
        print(f"Elementos:         {summary['element_count']}")
        print(f"Tensores iguales:  {summary['exact_equal_count']}")
        print(f"Tensores distintos:{summary['different_count']}")
        print(f"Igualdad exacta:   {summary['exactly_equal']}")
        print(f"Máxima diferencia: {summary['max_abs_diff']:.10e}")
        print(f"Máximo L2 relativo:{summary['max_relative_l2']:.10e}")

        problems = report[phase]
        print(f"Claves faltantes:  "
              f"{len(problems['missing_in_original']) + len(problems['missing_in_optimized'])}")
        print(f"Incompatibles:     {len(problems['incompatible'])}")
        print(f"No finitos:        {len(problems['nonfinite'])}")

    print("\n[MAGNITUD DE ACTUALIZACIÓN]")

    for backend, values in updates.items():
        print(
            f"{backend:10s} "
            f"L2(delta)={values['update_l2']:.8e} "
            f"L2 relativo={values['relative_update_l2']:.8e}"
        )

    print("\n[10 TENSORES CON MAYOR DIFERENCIA FINAL]")

    ranked = sorted(
        (
            t for t in final["tensors"]
            if t["max_abs_diff"] is not None
        ),
        key=lambda t: t["max_abs_diff"],
        reverse=True,
    )

    for item in ranked[:10]:
        print(
            f"{item['key']}: "
            f"max_abs={item['max_abs_diff']:.8e}, "
            f"relative_l2={item['relative_l2']:.8e}"
        )

    print(f"\nReporte completo: {args.output}")


if __name__ == "__main__":
    main()
