"""Shared utility functions for validation, paths, logging, and arrays."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config


SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def ensure_directories() -> None:
    """Create runtime directories required by the application."""
    for directory in (config.DATABASE_DIR, config.EMBEDDING_DIR, config.LOG_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str, log_path: Path) -> logging.Logger:
    """Create a file-backed logger without duplicate handlers."""
    ensure_directories()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def current_date_time() -> tuple[str, str]:
    """Return local date and time strings for SQLite metadata."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")


def validate_person_name(name: str) -> str:
    """Validate and normalize a person name that is also used as a filename."""
    normalized = name.strip()
    if not SAFE_NAME_RE.fullmatch(normalized):
        raise ValueError("Use 1-64 characters: letters, numbers, underscore, or hyphen.")
    return normalized


def embedding_path_for_name(name: str) -> Path:
    """Build the .npy path for a validated person name."""
    return config.EMBEDDING_DIR / f"{name}.npy"


def save_embedding_file(path: Path, embedding: np.ndarray) -> None:
    """Persist one embedding vector as a NumPy .npy file."""
    config.EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, embedding.astype(np.float32))


def load_embedding_file(path: Path) -> np.ndarray:
    """Load one embedding vector from a NumPy .npy file."""
    return np.load(path).astype(np.float32)


def validate_embedding(embedding: np.ndarray, dim: int = config.EMBEDDING_DIM) -> np.ndarray:
    """Validate shape and numeric safety, then return a float32 vector."""
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vector.shape != (dim,):
        raise ValueError(f"Embedding must have shape ({dim},), got {vector.shape}.")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Embedding contains NaN or infinity.")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Embedding norm is zero.")
    return vector


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Return an L2-normalized embedding for cosine similarity."""
    vector = validate_embedding(embedding)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def clamp_bbox(bbox: tuple[int, int, int, int], frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Clamp bounding-box coordinates to valid image boundaries."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(0, min(width, int(x2)))
    y2 = max(0, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bounding box after clamping.")
    return x1, y1, x2, y2
