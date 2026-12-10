
"""
Etapa 14.1.1 — Diagnóstico experimental del flujo LR-HR.

No modifica el modelo ni el entrenamiento.
Ejecutar desde la raíz del repositorio.
"""

from pathlib import Path
import math

import torch
import torch.nn.functional as F

from train_ckan_early import (
    find_images,
    load_images,
    make_patch,
)


HR_SIZE = 128
SCALE = 4
SEED = 123
VAL_IMAGES = 4

VAL_DIR = Path("dataset/validation/hr")


def describe_tensor(name, tensor):
    x = tensor.detach().float().cpu()

    print(f"\n{name}")
    print(f"  Shape: {tuple(x.shape)}")
    print(f"  Dtype: {x.dtype}")
    print(f"  Min:   {x.min().item():.6f}")
    print(f"  Max:   {x.max().item():.6f}")
    print(f"  Mean:  {x.mean().item():.6f}")
    print(f"  Std:   {x.std(unbiased=False).item():.6f}")

    for i, channel in enumerate(("R", "G", "B")):
        c = x[:, i]

        print(
            f"  {channel}: "
            f"mean={c.mean().item():.6f} "
            f"std={c.std(unbiased=False).item():.6f} "
            f"min={c.min().item():.6f} "
            f"max={c.max().item():.6f}"
        )


def psnr_rgb(pred, target):
    pred = ((pred.double() + 1.0) / 2.0).clamp(0, 1)
    target = ((target.double() + 1.0) / 2.0).clamp(0, 1)

    mse = (pred - target).square().mean().item()

    if mse == 0:
        return math.inf

    return -10.0 * math.log10(mse)


def bicubic_upscale(lr, hr):
    return F.interpolate(
        lr,
        size=hr.shape[-2:],
        mode="bicubic",
        align_corners=False,
    ).clamp(-1, 1)


def main():
    paths = find_images(VAL_DIR, VAL_IMAGES)
    images = load_images(paths, HR_SIZE)

    psnr_original = []
    psnr_antialias = []

    print("=" * 64)
    print("DIAGNOSTICO DEL FLUJO DE DATOS SRGAN-CKAN")
    print("=" * 64)

    for i in range(len(images)):
        step = i + 1

        lr, hr = make_patch(
            images,
            step,
            HR_SIZE,
            SCALE,
            SEED + 200000,
        )

        lr_repeat, hr_repeat = make_patch(
            images,
            step,
            HR_SIZE,
            SCALE,
            SEED + 200000,
        )

        print("\n" + "=" * 64)
        print(f"MUESTRA {step:02d}")
        print(f"Archivo: {paths[step % len(images)]}")
        print("=" * 64)

        # Integridad de los tensores.
        assert hr.shape == (1, 3, HR_SIZE, HR_SIZE)
        assert lr.shape == (
            1, 3, HR_SIZE // SCALE, HR_SIZE // SCALE
        )

        assert torch.isfinite(hr).all()
        assert torch.isfinite(lr).all()

        assert hr.min() >= -1 and hr.max() <= 1
        assert lr.min() >= -1 and lr.max() <= 1

        # Reproducibilidad exacta.
        assert torch.equal(lr, lr_repeat)
        assert torch.equal(hr, hr_repeat)

        print("Dimensiones: OK")
        print("Valores finitos: OK")
        print("Rango [-1,1]: OK")
        print("Reproducibilidad: OK")

        describe_tensor("HR", hr)
        describe_tensor("LR original", lr)

        # Baseline utilizado en la etapa 14.
        bicubic = bicubic_upscale(lr, hr)
        score = psnr_rgb(bicubic, hr)
        psnr_original.append(score)

        describe_tensor("Bicubica original", bicubic)

        # Degradación alternativa con antialiasing.
        lr_aa = F.interpolate(
            hr,
            size=lr.shape[-2:],
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(-1, 1)

        bicubic_aa = bicubic_upscale(lr_aa, hr)
        score_aa = psnr_rgb(bicubic_aa, hr)
        psnr_antialias.append(score_aa)

        lr_difference = (
            lr - lr_aa
        ).abs().mean().item()

        print("\nMETRICAS")
        print(f"  PSNR bicubica original: {score:.6f} dB")
        print(f"  PSNR con antialiasing:   {score_aa:.6f} dB")
        print(f"  Diferencia LR media:    {lr_difference:.8f}")

    print("\n" + "=" * 64)
    print("RESUMEN")
    print("=" * 64)

    mean_original = sum(psnr_original) / len(psnr_original)
    mean_aa = sum(psnr_antialias) / len(psnr_antialias)

    print(f"Muestras evaluadas: {len(images)}")
    print(f"PSNR medio bicubica original: {mean_original:.6f} dB")
    print(f"PSNR medio con antialiasing:   {mean_aa:.6f} dB")
    print("Todas las verificaciones de integridad superadas.")


if __name__ == "__main__":
    main()

