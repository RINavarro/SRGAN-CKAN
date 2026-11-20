"""
SRGAN-CKAN — Etapa 13.4

Evaluación de equivalencia funcional.

Protocolo A:
    Mismos pesos, distinto backend de bases B-spline.

Protocolo B:
    Pesos finales históricos de cada backend.

Métricas:
    - MAE entre predicciones
    - RMSE entre predicciones
    - Diferencia máxima absoluta
    - PSNR entre predicciones
    - PSNR de reconstrucción frente a HR

Las imágenes se normalizan a [-1, 1].
El PSNR se calcula en [0, 1].

No se realizan actualizaciones de parámetros.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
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
        default=Path("benchmark_results/stage13_functional"),
    )
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--hr-size", type=int, default=32)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16", "both"),
        default="both",
    )
    parser.add_argument(
        "--protocol",
        choices=("A-O", "A-P", "B", "all"),
        default="all",
        help=(
            "A-O: pesos originales compartidos; "
            "A-P: pesos optimizados compartidos; "
            "B: pesos históricos de cada backend; "
            "all: ejecutar los tres protocolos"
        ),
    )

    return parser.parse_args()


def validate_args(args):
    if args.samples < 1 or args.max_images < 1:
        raise ValueError(
            "samples y max-images deben ser positivos"
        )

    if args.hr_size <= 0 or args.scale <= 0:
        raise ValueError(
            "hr-size y scale deben ser positivos"
        )

    if args.hr_size % args.scale:
        raise ValueError(
            "hr-size debe ser divisible entre scale"
        )


def checkpoint_path(args, backend):
    return (
        args.checkpoint_root
        / backend
        / "final.pt"
    )


def load_checkpoint(args, backend):
    path = checkpoint_path(args, backend)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("step") != 100:
        raise RuntimeError(
            f"Se esperaba checkpoint de 100 pasos: {path}"
        )

    config = checkpoint.get("config", {})

    expected = {
        "blocks": args.blocks,
        "scale": args.scale,
        "hr_size": args.hr_size,
        "backend": backend,
    }

    for key, value in expected.items():
        if key in config and config[key] != value:
            raise RuntimeError(
                f"Configuración incompatible en {path}: "
                f"{key}={config[key]!r}, "
                f"esperado={value!r}"
            )

    return checkpoint


def assert_identical_weights(checkpoint_a, checkpoint_b):
    """
    Comprueba que los pesos utilizados por el
    protocolo A sean exactamente iguales.
    """
    a = checkpoint_a["model"]
    b = checkpoint_b["model"]

    if set(a) != set(b):
        raise RuntimeError(
            "Los state_dict tienen claves diferentes"
        )

    for key in a:
        if not torch.equal(a[key], b[key]):
            raise RuntimeError(
                f"Pesos diferentes en protocolo A: {key}"
            )


def predict(
    args,
    checkpoint,
    backend,
    lr_cpu,
    precision,
):
    """
    Construye y ejecuta un único generador.

    Solo existe un generador en GPU a la vez.
    """
    set_seed(args.seed)

    model_args = SimpleNamespace(
        backend=backend,
        blocks=args.blocks,
        scale=args.scale,
    )

    model = build_model(model_args)

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    model = model.to("cuda").eval()

    lr = lr_cpu.to("cuda")

    with torch.inference_mode():
        if precision == "bf16":
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                prediction = model(lr)
        else:
            prediction = model(lr)

        result = (
            prediction.detach()
            .float()
            .cpu()
            .clone()
        )

    del prediction, model, lr

    if not torch.isfinite(result).all():
        raise RuntimeError(
            "La predicción contiene valores no finitos"
        )

    return result


def normalize_01(x):
    """
    Convierte [-1, 1] a [0, 1].

    Se utiliza clamp únicamente para calcular
    métricas de reconstrucción.
    """
    return ((x.double() + 1.0) / 2.0).clamp(0, 1)


def prediction_metrics(a, b):
    """
    Comparación directa de dos salidas.

    Las diferencias se calculan en escala [-1, 1].
    Para PSNR se utiliza un rango dinámico de 2.
    """
    if a.shape != b.shape:
        raise RuntimeError(
            f"Formas incompatibles: {a.shape}, {b.shape}"
        )

    delta = a.double() - b.double()

    mae = delta.abs().mean().item()
    mse = delta.square().mean().item()
    rmse = math.sqrt(mse)
    max_abs = delta.abs().max().item()

    psnr = (
        math.inf
        if mse == 0
        else 10.0 * math.log10(4.0 / mse)
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs": max_abs,
        "psnr_between_outputs": psnr,
    }


def reconstruction_psnr(prediction, hr):
    """
    PSNR RGB respecto de HR, en [0, 1].

    No es PSNR(Y) y no debe compararse
    directamente con métricas históricas
    calculadas sobre luminancia.
    """
    prediction = normalize_01(prediction)
    reference = normalize_01(hr)

    if prediction.shape != reference.shape:
        raise RuntimeError(
            "Predicción y HR tienen formas distintas"
        )

    mse = (
        (prediction - reference)
        .square()
        .mean()
        .item()
    )

    return (
        math.inf
        if mse == 0
        else -10.0 * math.log10(mse)
    )


def summarize(rows):
    """
    Resumen por protocolo y precisión.

    El PSNR de comparación se obtiene a partir
    del RMSE cuadrático agregado, no del promedio
    aritmético de valores PSNR individuales.
    """
    groups = {}

    for row in rows:
        key = (row["protocol"], row["precision"])
        groups.setdefault(key, []).append(row)

    result = []

    for (protocol, precision), values in groups.items():
        mean_mae = float(np.mean([
            r["mae"] for r in values
        ]))

        mean_mse = float(np.mean([
            r["rmse"] ** 2 for r in values
        ]))

        aggregate_psnr = (
            math.inf
            if mean_mse == 0
            else 10 * math.log10(4.0 / mean_mse)
        )

        result.append({
            "protocol": protocol,
            "precision": precision,
            "samples": len(values),
            "mean_mae": mean_mae,
            "aggregate_rmse": math.sqrt(mean_mse),
            "max_abs": max(
                r["max_abs"] for r in values
            ),
            "aggregate_psnr_between_outputs":
                aggregate_psnr,
            "mean_psnr_hr_a": float(np.mean([
                r["psnr_hr_a"] for r in values
            ])),
            "mean_psnr_hr_b": float(np.mean([
                r["psnr_hr_b"] for r in values
            ])),
            "mean_psnr_hr_delta": float(np.mean([
                r["psnr_hr_delta"] for r in values
            ])),
        })

    return result



def evaluate_case(
    args,
    protocol,
    precision,
    sample,
    lr,
    hr,
    checkpoint_original,
    checkpoint_optimized,
):
    """
    Etapa 13.4.1: comparación funcional simétrica.

    A-O:
        original(theta_O) vs optimized(theta_O)

    A-P:
        original(theta_P) vs optimized(theta_P)

    B:
        original(theta_O) vs optimized(theta_P)

    En todos los casos:
        - Misma entrada LR.
        - Misma referencia HR.
        - Misma precisión.
        - Modo de evaluación.
        - Sin actualizaciones de parámetros.
    """

    if protocol == "A-O":
        checkpoint_a = checkpoint_original
        checkpoint_b = checkpoint_original

        weights_a = "original"
        weights_b = "original"

    elif protocol == "A-P":
        checkpoint_a = checkpoint_optimized
        checkpoint_b = checkpoint_optimized

        weights_a = "optimized"
        weights_b = "optimized"

    elif protocol == "B":
        checkpoint_a = checkpoint_original
        checkpoint_b = checkpoint_optimized

        weights_a = "original"
        weights_b = "optimized"

    else:
        raise ValueError(
            f"Protocolo desconocido: {protocol}"
        )

    # El backend original siempre se evalúa
    # con el checkpoint seleccionado para A.
    output_a = predict(
        args,
        checkpoint_a,
        "original",
        lr,
        precision,
    )

    # El backend optimizado siempre se evalúa
    # con el checkpoint seleccionado para B.
    output_b = predict(
        args,
        checkpoint_b,
        "optimized",
        lr,
        precision,
    )

    metrics = prediction_metrics(
        output_a,
        output_b,
    )

    psnr_a = reconstruction_psnr(
        output_a,
        hr,
    )

    psnr_b = reconstruction_psnr(
        output_b,
        hr,
    )

    return {
        "protocol": protocol,
        "precision": precision,
        "sample": sample,
        "backend_a": "original",
        "backend_b": "optimized",
        "weights_a": weights_a,
        "weights_b": weights_b,
        **metrics,
        "psnr_hr_a": psnr_a,
        "psnr_hr_b": psnr_b,
        "psnr_hr_delta": psnr_b - psnr_a,
    }



def main():
    args = parse_args()
    validate_args(args)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Se requiere CUDA para esta evaluación"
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

    original = load_checkpoint(
        args, "original"
    )

    optimized = load_checkpoint(
        args, "optimized"
    )

    protocols = (
        ["A-O", "A-P", "B"]
        if args.protocol == "all"
        else [args.protocol]
    )

    precisions = (
        ["fp32", "bf16"]
        if args.precision == "both"
        else [args.precision]
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
            args.output_dir
            / "functional_equivalence_symmetric.csv"
    )

    json_path = (
            args.output_dir
            / "functional_equivalence_symmetric.json"
    )

    rows = []

    print("=" * 65)
    print("SRGAN-CKAN — ETAPA 13.4")
    print("=" * 65)
    print("Protocolos:", protocols)
    print("Precisiones:", precisions)
    print("Muestras:", args.samples)

    # Los pasos empiezan en 1, como en la etapa 12.
    # La semilla cambia para evitar reutilizar
    # exactamente la secuencia histórica de parches.
    evaluation_seed = args.seed + 100000

    for sample in range(1, args.samples + 1):
        lr, hr = make_patch(
            images,
            sample,
            args.hr_size,
            args.scale,
            evaluation_seed,
        )

        for precision in precisions:
            for protocol in protocols:
                row = evaluate_case(
                    args,
                    protocol,
                    precision,
                    sample,
                    lr,
                    hr,
                    original,
                    optimized,
                )

                rows.append(row)

        if sample == 1 or sample % 5 == 0:
            print(
                f"Muestras procesadas: "
                f"{sample}/{args.samples}"
            )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)

    report = {
        "configuration": {
            "samples": args.samples,
            "max_images": args.max_images,
            "hr_size": args.hr_size,
            "scale": args.scale,
            "blocks": args.blocks,
            "seed": args.seed,
            "evaluation_seed": evaluation_seed,
            "data_dir": str(args.data_dir),
            "checkpoint_root": str(
                args.checkpoint_root
            ),
            "protocols": protocols,
            "precisions": precisions,
            "psnr_domain": "RGB [0,1]",
            "evaluation_split_verified": False,
        },
        "summary": summary,
    }

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
            default=lambda x: (
                "Infinity"
                if isinstance(x, float) and math.isinf(x)
                else str(x)
            ),
        ),
        encoding="utf-8",
    )

    print("\nRESUMEN")
    for entry in summary:
        print(
            f"Protocolo={entry['protocol']} "
            f"precision={entry['precision']} "
            f"MAE={entry['mean_mae']:.8e} "
            f"RMSE={entry['aggregate_rmse']:.8e} "
            f"MaxAbs={entry['max_abs']:.8e} "
            f"PSNR_HR_A={entry['mean_psnr_hr_a']:.4f} "
            f"PSNR_HR_B={entry['mean_psnr_hr_b']:.4f}"
            f"DeltaPSNR={entry['mean_psnr_hr_delta']:+.6f} "
        )

    print("\nArchivos:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
