"""Safe file reading restricted to an allowed project root."""
from __future__ import annotations

from pathlib import Path

MAX_BYTES = 1_000_000
LANGS = {".py": "python", ".js": "javascript", ".ts": "typescript", ".html": "html",
         ".css": "css", ".json": "json", ".md": "markdown", ".txt": "text", ".cpp": "c++",
         ".c": "c", ".java": "java", ".cs": "c#"}


def resolve_inside(root: Path, path: Path) -> Path:
    root = Path(root).resolve()
    p = Path(path)
    p = (root / p).resolve() if not p.is_absolute() else p.resolve()
    if root != p and root not in p.parents:
        raise PermissionError(f"دسترسی خارج از پوشهٔ پروژه مجاز نیست: {p}")
    return p


def read_file(root: Path, path: Path) -> str:
    p = resolve_inside(root, path)
    if p.stat().st_size > MAX_BYTES:
        raise ValueError("فایل بیش از حد بزرگ است")
    return p.read_text(encoding="utf-8", errors="replace")


def detect_language(path: Path) -> str:
    return LANGS.get(Path(path).suffix.lower(), "unknown")
