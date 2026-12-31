from __future__ import annotations

import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

LOG = logging.getLogger("dai")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_LIMIT_BYTES = int(float(os.getenv("DAI_DATA_MAX_GB", "9.0")) * (1024 ** 3))


def setup_logging() -> None:
    logging.basicConfig(
        level=os.getenv("DAI_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        value = yaml.safe_load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def data_root() -> Path:
    """All downloaded/prepared data, HF cache and tokenizer files live here."""
    root = Path(os.getenv("DAI_DATA_ROOT", str(PROJECT_ROOT / "data"))).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def checkpoint_root() -> Path:
    """Model and optimizer checkpoints live in project/checkpoint (singular)."""
    root = Path(os.getenv("DAI_CHECKPOINT_ROOT", str(PROJECT_ROOT / "checkpoint"))).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def directory_size_bytes(path: str | Path) -> int:
    base = Path(path)
    if not base.exists():
        return 0
    total = 0
    for item in base.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def enforce_data_limit(*, extra_bytes: int = 0) -> None:
    """Abort before the project's data directory exceeds its configured cap."""
    root = data_root()
    used = directory_size_bytes(root) + max(0, int(extra_bytes))
    if used > DEFAULT_DATA_LIMIT_BYTES:
        raise RuntimeError(
            f"DAI data folder exceeded the {DEFAULT_DATA_LIMIT_BYTES / (1024 ** 3):.2f} GiB limit "
            f"(current size: {used / (1024 ** 3):.2f} GiB). Remove unused data or lower the dataset budgets."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # This project is CPU-only; do not use CUDA even when present.
        LOG.warning("CUDA is present but DAI-100M is configured to train on CPU only.")


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def normalize_persian(text: str) -> str:
    """Conservative Persian text normalization; preserves semantics and punctuation."""
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک")
    text = text.replace("ۀ", "هٔ")
    text = text.replace("ـ", "")
    text = text.replace("\u200c\u200c", "\u200c")
    text = re.sub(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]", " ", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_HTML_RE = re.compile(r"<[^>]{1,500}>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)


def clean_document(text: str, *, scrub_pii: bool = True) -> str:
    text = _HTML_RE.sub(" ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = _URL_RE.sub(" ", text)
    if scrub_pii:
        text = _EMAIL_RE.sub(" [EMAIL] ", text)
        text = _PHONE_RE.sub(" [PHONE] ", text)
    text = normalize_persian(text)
    # Reject binary-looking / mostly-symbolic fragments.
    if len(text) < 40:
        return ""
    alpha_num = sum(ch.isalnum() for ch in text)
    if alpha_num / max(1, len(text)) < 0.28:
        return ""
    return text
