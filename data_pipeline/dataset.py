import os
import io
import zipfile
import shutil
import urllib.request
import platform
from pathlib import Path
from typing import Tuple, Optional

from PIL import Image
import torchvision.transforms as T
import torch
from torch.utils.data import Dataset

# ---------------- Paths / utils tipo datasets.py original ----------------

DIV2K_URLS = {
    "train_HR": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "valid_HR": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}


def project_root() -> Path:
    # raíz del proyecto (SRGAN-CKAN)
    return Path(__file__).resolve().parents[1]


def internal_data_root() -> Path:
    # datasets se guardan en SRGAN-CKAN/datasets/
    return project_root() / "datasets"


def autosr_hr_dir() -> Path:
    return internal_data_root() / "AutoSR" / "HR"


def div2k_root() -> Path:
    return internal_data_root() / "DIV2K"


def div2k_train_hr() -> Path:
    return div2k_root() / "train_HR"


def _has_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _free_gb(path: Path) -> float:
    st = shutil.disk_usage(str(path))
    return st.free / (1024**3)


def _download_to(path: Path, url: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp, open(path, "wb") as f:
        shutil.copyfileobj(resp, f)


def _extract_zip(zip_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)


def _try_download_sets(mirrors, dest_tmp: Path, hr_dir: Path) -> int:
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    count = 0
    for name, url in mirrors:
        try:
            zbytes = urllib.request.urlopen(url, timeout=60).read()
            with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                for m in zf.infolist():
                    p = Path(m.filename)
                    if p.suffix.lower() in exts and not p.is_dir():
                        zf.extract(m, dest_tmp)
            for p in dest_tmp.rglob("*"):
                if p.suffix.lower() in exts:
                    out = hr_dir / p.name
                    if not out.exists():
                        shutil.copy2(p, out)
                        count += 1
            shutil.rmtree(dest_tmp, ignore_errors=True)
            dest_tmp.mkdir(parents=True, exist_ok=True)
        except Exception:
            continue
    return count


def ensure_internal_dataset() -> Optional[Path]:
    """
    Intenta descargar Set5/Set14; NO genera sintético.
    Regresa Path con HR si tuvo éxito; si no, None.
    """
    hr_dir = autosr_hr_dir()
    if any(hr_dir.glob("*.png")):
        return hr_dir

    mirrors = [
        ("Set5", "https://github.com/jbhuang0604/SRBenchmark/raw/master/datasets/Set5.zip"),
        ("Set14", "https://github.com/jbhuang0604/SRBenchmark/raw/master/datasets/Set14.zip"),
    ]
    tmp = hr_dir.parent / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    got = _try_download_sets(mirrors, tmp, hr_dir)
    return hr_dir if got > 0 else None


def ensure_div2k(auto: bool = True, full: bool = False) -> Optional[Path]:
    """
    Intenta descargar DIV2K train_HR.
      - auto=True: solo descarga si hay GPU y >=15GB libres.
      - full=True: fuerza descarga aunque no haya GPU (cuidado con espacio).
    Regresa Path a train_HR o None.
    """
    root = div2k_root()
    train_hr = div2k_train_hr()
    if any(train_hr.glob("*.png")):
        return train_hr

    if not full and not auto:
        return None

    if full or (auto and _has_gpu() and _free_gb(project_root()) >= 15.0):
        try:
            zip_path = root / "DIV2K_train_HR.zip"
            if not zip_path.exists():
                _download_to(zip_path, DIV2K_URLS["train_HR"])
            _extract_zip(zip_path, root)
            extracted = root / "DIV2K_train_HR"
            if extracted.exists() and not train_hr.exists():
                extracted.rename(train_hr)
            return train_hr if any(train_hr.glob("*.png")) else None
        except Exception:
            return None
    return None


# ---------------- Utils de imagen para el Dataset ----------------


def resize_max(img: Image.Image, max_size: int = 720) -> Image.Image:
    """Reescala manteniendo proporción para que el lado mayor sea <= max_size."""
    w, h = img.size
    max_wh = max(w, h)
    if max_wh <= max_size:
        return img
    scale = max_size / max_wh
    new_w = int(w * scale)
    new_h = int(h * scale)
    return img.resize((new_w, new_h), Image.BICUBIC)


def center_crop_square(img: Image.Image, size: int) -> Image.Image:
    """Recorte cuadrado centrado de tamaño size x size."""
    w, h = img.size
    if w < size or h < size:
        img = img.resize((max(w, size), max(h, size)), Image.BICUBIC)
        w, h = img.size

    left = (w - size) // 2
    top = (h - size) // 2
    right = left + size
    bottom = top + size
    return img.crop((left, top, right, bottom))


# ---------------- SRGANDataset ----------------


class SRGANDataset(Dataset):
    """
    Dataset para SRGAN.

    Estructura objetivo después de poblar:

        dataset/
          train/hr/*.png
          validation/hr/*.png

    Comportamiento:
      - Crea dataset/{split}/hr si no existe.
      - Si está vacío:
          * intenta DIV2K (ensure_div2k(auto=True, full=False))
          * si no, intenta Set5/Set14 (ensure_internal_dataset())
          * si TODO falla, lanza RuntimeError pidiéndote meter imágenes reales.
      - Cada imagen HR se clamp a 'max_resolution' (ej. 720p).
      - HR final es 'hr_size'x'hr_size'; LR se genera con factor 'scale'.
    """

    def __init__(
        self,
        split: str = "train",
        root: str = "dataset",
        hr_size: int = 128,
        scale: int = 4,
        max_resolution: int = 720,
    ) -> None:
        super().__init__()

        assert split in ("train", "validation"), "split debe ser 'train' o 'validation'"

        self.root = Path(root)
        self.hr_dir = self.root / split / "hr"
        self.hr_size = hr_size
        self.scale = scale
        self.max_resolution = max_resolution

        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

        # 1) asegurar carpeta
        if not self.hr_dir.is_dir():
            self.hr_dir.mkdir(parents=True, exist_ok=True)

        # 2) ver si ya hay imágenes
        files = [
            p for p in sorted(self.hr_dir.iterdir())
            if p.suffix.lower() in exts and p.is_file()
        ]

        # 3) si está vacío: poblar desde DIV2K o Set5/Set14
        if not files:
            src_root: Optional[Path] = None

            # a) DIV2K automático (solo si hay GPU y suficiente espacio)
            src_root = ensure_div2k(auto=True, full=False)

            # b) fallback: Set5/Set14
            if src_root is None:
                src_root = ensure_internal_dataset()

            if src_root is None:
                raise RuntimeError(
                    f"No hay imágenes en {self.hr_dir} y no se pudo descargar DIV2K/Set5/Set14.\n"
                    f"- Verifica tu conexión a internet, o\n"
                    f"- Descarga tú mismo un dataset y copia imágenes HR a:\n"
                    f"    {self.hr_dir}"
                )

            src_root = Path(src_root)
            for p in sorted(src_root.iterdir()):
                if p.suffix.lower() in exts and p.is_file():
                    dest = self.hr_dir / p.name
                    if not dest.exists():
                        shutil.copy2(p, dest)

            files = [
                p for p in sorted(self.hr_dir.iterdir())
                if p.suffix.lower() in exts and p.is_file()
            ]

        if not files:
            raise RuntimeError(f"No se encontraron imágenes reales en: {self.hr_dir}")

        self.files = files
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=(0.5, 0.5, 0.5),
                                     std=(0.5, 0.5, 0.5))  # [0,1] → [-1,1]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path = self.files[idx]
        img = Image.open(path).convert("RGB")

        # clamp resolución a max_resolution (e.g. 720p)
        img = resize_max(img, max_size=self.max_resolution)

        # HR cuadrado hr_size
        hr_img = center_crop_square(img, self.hr_size)

        # LR por downscale bicúbico
        lr_img = hr_img.resize(
            (self.hr_size // self.scale, self.hr_size // self.scale),
            Image.BICUBIC,
        )

        hr_tensor = self.to_tensor(hr_img)
        lr_tensor = self.to_tensor(lr_img)

        hr_tensor = self.normalize(hr_tensor)
        lr_tensor = self.normalize(lr_tensor)

        return lr_tensor, hr_tensor
