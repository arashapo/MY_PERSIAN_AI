"""Safe file reading restricted to an allowed project root."""
from __future__ import annotations

import os
from pathlib import Path

MAX_BYTES = 1_000_000
LANGS = {".py": "python", ".js": "javascript", ".ts": "typescript", ".html": "html",
         ".css": "css", ".json": "json", ".md": "markdown", ".txt": "text", ".cpp": "c++",
         ".c": "c", ".java": "java", ".cs": "c#"}


def resolve_inside(root: Path, path: Path) -> Path:
    root = Path(root).resolve(strict=True)
    p = Path(path)
    p = (root / p).resolve(strict=False) if not p.is_absolute() else p.resolve(strict=False)
    if root != p and root not in p.parents:
        raise PermissionError(f"دسترسی خارج از پوشهٔ پروژه مجاز نیست: {p}")
    return p


def read_file(root: Path, path: Path) -> str:
    p = resolve_inside(root, path)
    if not p.is_file() or p.is_symlink():
        raise ValueError("مسیر باید یک فایل عادی داخل پروژه باشد")
    if p.stat().st_size > MAX_BYTES:
        raise ValueError("فایل بیش از حد بزرگ است")
    # O_NOFOLLOW blocks a final-component symlink swap on platforms that support it.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(p, flags)
    try:
        with os.fdopen(fd, "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except Exception:
        raise
    if len(data) > MAX_BYTES:
        raise ValueError("فایل بیش از حد بزرگ است")
    return data.decode("utf-8", errors="replace")


def detect_language(path: Path) -> str:
    return LANGS.get(Path(path).suffix.lower(), "unknown")
