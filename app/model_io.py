"""Load/save the trained model as several small chunk files.

GitHub's web uploader rejects files larger than 25 MB, and the trained model is ~40 MB, so it is
stored as `model_parts/model.part001`, `part002`, ... (each well under 25 MB). They are simply the
byte-slices of one normal joblib file; loading joins them in memory (nothing is written to disk,
so it also works on Vercel's read-only filesystem).
"""
from __future__ import annotations

import io
from pathlib import Path

import joblib

PARTS_DIR_NAME = "model_parts"
PART_PREFIX = "model.part"
CHUNK_BYTES = 12 * 1024 * 1024  # 12 MB per file


def _parts(base_dir: Path) -> list[Path]:
    return sorted((Path(base_dir) / PARTS_DIR_NAME).glob(f"{PART_PREFIX}*"))


def load_model(base_dir: Path):
    """Load the model from chunk files (preferred) or a single model.joblib if present."""
    base_dir = Path(base_dir)
    parts = _parts(base_dir)
    if parts:
        buf = io.BytesIO(b"".join(p.read_bytes() for p in parts))
        return joblib.load(buf)
    single = base_dir / "model.joblib"
    if single.exists():
        return joblib.load(single)
    raise FileNotFoundError(f"No model found in {base_dir}: expected {PARTS_DIR_NAME}/{PART_PREFIX}* or model.joblib")


def has_model(base_dir: Path) -> bool:
    return bool(_parts(base_dir)) or (Path(base_dir) / "model.joblib").exists()


def save_model(obj, base_dir: Path) -> list[Path]:
    """Serialize with lzma compression and write as <=12 MB chunk files."""
    base_dir = Path(base_dir)
    out_dir = base_dir / PARTS_DIR_NAME
    out_dir.mkdir(exist_ok=True)
    for old in _parts(base_dir):
        old.unlink()
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=("lzma", 3))
    data = buf.getvalue()
    written = []
    for i in range(0, len(data), CHUNK_BYTES):
        p = out_dir / f"{PART_PREFIX}{i // CHUNK_BYTES + 1:03d}"
        p.write_bytes(data[i : i + CHUNK_BYTES])
        written.append(p)
    return written
