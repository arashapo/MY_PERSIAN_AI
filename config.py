"""Central configuration. All paths use pathlib and are relative to this file,
so the project works from D:\\MY_PERSIAN_AI or any other folder."""
from __future__ import annotations

import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PATHS = {
    "raw": ROOT / "datasets" / "raw",
    "processed": ROOT / "datasets" / "processed",
    "training": ROOT / "datasets" / "training",
    "checkpoints": ROOT / "models" / "checkpoints",
    "configurations": ROOT / "models" / "configurations",
    "database": ROOT / "storage" / "database",
    "conversations": ROOT / "storage" / "conversations",
    "backups": ROOT / "storage" / "backups",
    "logs": ROOT / "logs",
}
SETTINGS_FILE = PATHS["configurations"] / "settings.json"
TOKENIZER_FILE = PATHS["configurations"] / "tokenizer.json"
MODEL_CONFIG_FILE = PATHS["configurations"] / "model.json"
DB_FILE = PATHS["database"] / "memory.db"

# Very small model: ~0.2M parameters, a few MB of RAM.
DEFAULT_MODEL_CFG = {"block_size": 64, "n_layer": 2, "n_head": 4, "n_embd": 64}
DEFAULT_VOCAB_SIZE = 700

# Privacy-first defaults: everything that stores or sends data is OFF.
DEFAULT_SETTINGS = {
    "internet_enabled": False,
    "long_term_memory_enabled": False,
    "save_conversations": False,
    "batch_size": 8,
    "learning_rate": 3e-3,
    "min_free_ram_mb": 700,
    "project_folder": "",
    "ollama_url": "http://127.0.0.1:11434",
    "ollama_model": "qwen2.5-coder:3b",
}


def ensure_dirs() -> None:
    for p in PATHS.values():
        p.mkdir(parents=True, exist_ok=True)


def load_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    try:
        if SETTINGS_FILE.exists():
            s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except Exception:
        get_logger().exception("settings load failed")
    return s


def save_settings(s: dict) -> None:
    ensure_dirs()
    SETTINGS_FILE.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")


_logger = None


def get_logger() -> logging.Logger:
    global _logger
    if _logger is None:
        ensure_dirs()
        _logger = logging.getLogger("mj")
        _logger.setLevel(logging.INFO)
        h = logging.FileHandler(PATHS["logs"] / "app.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        _logger.addHandler(h)
    return _logger


def free_ram_mb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e6
    except Exception:
        return None


def process_ram_mb():
    try:
        import os
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return None
