"""Etapa 14: entrenamiento exploratorio reproducible de SRResNet-CKAN x4.

Ejecutar desde la raiz del repositorio. Reutiliza funciones de train_ckan_early.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from train_ckan_early import (
    find_images,
    load_images,
    make_patch,
    gradient_norm,
    set_seed,
)

from models.Generator import Generator

TRAIN_FIELDS = ["step", "loss", "grad_norm", "step_ms", "peak_allocated_mib"]
VAL_FIELDS = ["step", "mean_mse_rgb", "mean_psnr_rgb_db", "psnr_from_mean_mse_rgb_db"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("datasets/DIV2K/train_HR"))
    p.add_argument("--val-dir", type=Path, default=Path("datasets/DIV2K/valid_HR"))
    p.add_argument("--output-dir", type=Path, default=Path("benchmark_results/stage14_exploratory/optimized_x4"))
    p.add_argument("--backend", choices=("original", "optimized"), default="optimized")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--hr-size", type=int, default=128)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max-images", type=int, default=32)
    p.add_argument("--val-images", type=int, default=4)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument(
        "--checkpoint-chunks",
        action="store_true",
        help="Activa checkpointing interno por fragmento CKAN",
    )
    a = p.parse_args()
    if a.steps < 1 or a.blocks < 1 or a.hr_size < 16 or a.hr_size % a.scale or a.scale not in (2, 4, 8):
        p.error("steps/blocks deben ser positivos; hr-size >=16 divisible por scale (2,4,8)")
    if a.lr <= 0 or min(a.max_images, a.val_images, a.log_every, a.eval_every, a.save_every) < 1:
        p.error("lr y limites/intervalos deben ser positivos")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("Se requiere GPU CUDA con soporte BF16")
    return a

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
        checkpoint_chunks=args.checkpoint_chunks,
    )

def config_for(a, train_paths, val_paths):
    return {
        "backend": a.backend, "blocks": a.blocks, "scale": a.scale,
        "hr_size": a.hr_size, "lr": a.lr, "seed": a.seed,
        "train_paths": [str(p.resolve()) for p in train_paths],
        "val_paths": [str(p.resolve()) for p in val_paths],
        "precision": "autocast_bf16", "loss": "MSE", "batch_size": 1,
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0),
        "checkpoint_chunks": a.checkpoint_chunks,
    }


def save_checkpoint(path, model, optimizer, step, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "config": config,
        "rng_python": random.getstate(),
        "rng_numpy": (lambda s: (s[0], s[1].tolist(), s[2], s[3], s[4]))(np.random.get_state()),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all(),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore_checkpoint(path, model, optimizer, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    old = state["config"]
    for key in (
            "backend",
            "blocks",
            "scale",
            "hr_size",
            "lr",
            "seed",
            "train_paths",
            "val_paths",
            "precision",
            "loss",
            "batch_size",
            "checkpoint_chunks",
    ):
        if old.get(key, False) != config[key]:
            raise ValueError(
                f"Checkpoint incompatible: {key}: "
                f"{old.get(key)!r} != {config[key]!r}"
            )
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["rng_python"])
    np_state = state["rng_numpy"]
    np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), np_state[2], np_state[3], np_state[4]))
    torch.set_rng_state(state["rng_torch"])
    torch.cuda.set_rng_state_all(state["rng_cuda"])
    return int(state["step"])


def to_image(x):
    x = ((x.detach().float().cpu().squeeze(0).clamp(-1, 1) + 1) * 0.5)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def save_visuals(folder, index, lr, pred, hr):
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f"sample_{index:02d}"
    to_image(lr).save(folder / f"{prefix}_lr.png")
    to_image(pred).save(folder / f"{prefix}_sr.png")
    to_image(hr).save(folder / f"{prefix}_hr.png")
    # Bicubic baseline: la entrada LR se encuentra en [-1,1].
    baseline = F.interpolate(lr.float(), size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(-1, 1)
    to_image(baseline).save(folder / f"{prefix}_bicubic.png")


def validate(model, images, a, step, save_images=True):
    model.eval()
    mses, psnrs = [], []
    folder = a.output_dir / "samples" / f"step_{step:06d}"
    with torch.inference_mode():
        for i in range(len(images)):
            # Semilla y parche fijos para comparar exactamente las mismas muestras.
            lr, hr = make_patch(images, i + 1, a.hr_size, a.scale, a.seed + 200000)
            lr_cuda = lr.cuda(non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model(lr_cuda)
            pred_cpu = pred.float().cpu()
            if not torch.isfinite(pred_cpu).all():
                raise RuntimeError(f"Prediccion no finita en validacion, paso {step}")
            # PSNR RGB: dominio [0,1], clamp de ambas imagenes.
            p = ((pred_cpu.double() + 1) / 2).clamp(0, 1)
            target = ((hr.double() + 1) / 2).clamp(0, 1)
            mse = (p - target).square().mean().item()
            mses.append(mse)
            psnrs.append(-10 * math.log10(mse) if mse > 0 else math.inf)
            if save_images:
                save_visuals(folder, i + 1, lr, pred_cpu, hr)
    model.train()
    mean_mse = float(np.mean(mses))
    return {
        "step": step,
        "mean_mse_rgb": mean_mse,
        "mean_psnr_rgb_db": float(np.mean(psnrs)),
        "psnr_from_mean_mse_rgb_db": -10 * math.log10(mean_mse) if mean_mse > 0 else math.inf,
    }


def ensure_csv(path, fields, resume):
    if resume:
        if not path.is_file():
            raise FileNotFoundError(f"Falta CSV para reanudacion: {path}")
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields:
                raise RuntimeError(f"Columnas inesperadas en {path}")
            rows = list(reader)
        return rows
    return []


def write_csv_atomic(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def main():
    a = parse_args()
    set_seed(a.seed)
    train_paths = find_images(a.data_dir, a.max_images)
    val_paths = find_images(a.val_dir, a.val_images)
    if set(p.resolve() for p in train_paths) & set(p.resolve() for p in val_paths):
        raise ValueError("Entrenamiento y validacion comparten archivos")
    train_images = load_images(train_paths, a.hr_size)
    val_images = load_images(val_paths, a.hr_size)
    config = config_for(a, train_paths, val_paths)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = a.output_dir / "config.json"
    train_csv = a.output_dir / "training.csv"
    val_csv = a.output_dir / "validation.csv"
    if a.resume is None and (config_path.exists() or train_csv.exists() or val_csv.exists()):
        raise FileExistsError(f"Directorio con experimento previo: {a.output_dir}; usa --resume u otro output-dir")
    if a.resume is not None and not config_path.is_file():
        raise FileNotFoundError(f"No existe configuracion de la corrida: {config_path}")
    if a.resume is not None and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("config.json no coincide con la configuracion solicitada")
    set_seed(a.seed)
    model = build_model(a).cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    start_step = 0
    if a.resume is not None:
        start_step = restore_checkpoint(a.resume, model, optimizer, config)
        if a.steps <= start_step:
            raise ValueError(f"--steps ({a.steps}) debe superar el paso reanudado ({start_step})")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    training_rows = ensure_csv(train_csv, TRAIN_FIELDS, a.resume is not None)
    validation_rows = ensure_csv(val_csv, VAL_FIELDS, a.resume is not None)
    if a.resume is not None:
        # Un checkpoint puede ser anterior a las ultimas filas si hubo una interrupcion.
        training_rows = [r for r in training_rows if int(r["step"]) <= start_step]
        validation_rows = [r for r in validation_rows if int(r["step"]) <= start_step]
        if not training_rows or int(training_rows[-1]["step"]) != start_step:
            raise RuntimeError("training.csv no contiene el paso del checkpoint reanudado")
        write_csv_atomic(train_csv, TRAIN_FIELDS, training_rows)
        write_csv_atomic(val_csv, VAL_FIELDS, validation_rows)
    else:
        write_csv_atomic(train_csv, TRAIN_FIELDS, training_rows)
        write_csv_atomic(val_csv, VAL_FIELDS, validation_rows)
        baseline = validate(model, val_images, a, 0)
        validation_rows.append(baseline)
        write_csv_atomic(val_csv, VAL_FIELDS, validation_rows)
        save_checkpoint(a.output_dir / "checkpoints" / "step_000000.pt", model, optimizer, 0, config)
        print(f"Validacion inicial: PSNR RGB={baseline['mean_psnr_rgb_db']:.3f} dB", flush=True)
    print(f"Backend={a.backend} | x{a.scale} | bloques={a.blocks} | HR={a.hr_size} | pasos={start_step}->{a.steps}", flush=True)
    device = torch.device("cuda")
    for step in range(start_step + 1, a.steps + 1):
        lr, hr = make_patch(train_images, step, a.hr_size, a.scale, a.seed)
        lr, hr = lr.to(device), hr.to(device)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(lr)
            loss = F.mse_loss(pred.float(), hr.float())
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss no finita en paso {step}")
        loss.backward()
        grad = gradient_norm(model)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        row = {"step": step, "loss": loss.item(), "grad_norm": grad, "step_ms": elapsed_ms, "peak_allocated_mib": peak}
        training_rows.append(row)
        write_csv_atomic(train_csv, TRAIN_FIELDS, training_rows)
        if step == 1 or step % a.log_every == 0 or step == a.steps:
            print(f"step={step:05d} loss={row['loss']:.6f} grad={grad:.5f} time={elapsed_ms:.1f}ms VRAM={peak:.1f}MiB", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            result = validate(model, val_images, a, step)
            validation_rows = [r for r in validation_rows if int(r["step"]) != step]
            validation_rows.append(result)
            write_csv_atomic(val_csv, VAL_FIELDS, validation_rows)
            print(f"  VALIDACION step={step}: PSNR_RGB={result['mean_psnr_rgb_db']:.4f} dB", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            path = a.output_dir / "checkpoints" / f"step_{step:06d}.pt"
            save_checkpoint(path, model, optimizer, step, config)
            print(f"  checkpoint: {path}", flush=True)
    print(f"Finalizado: {a.output_dir}")


if __name__ == "__main__":
    main()
