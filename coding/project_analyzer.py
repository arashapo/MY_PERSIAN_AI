"""Project-level analysis: bounded file traversal and Python diagnostics."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from coding.code_reader import MAX_BYTES
from coding.error_detector import analyze_source

SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", "node_modules", ".idea", "dist", "build",
             ".tox", ".mypy_cache", ".pytest_cache"}


def iter_files(root: Path, limit: int = 3000):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    count = 0
    for current, dirs, files in __import__("os").walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS
                         and not (Path(current) / d).is_symlink())
        for name in sorted(files):
            p = Path(current) / name
            if p.is_symlink() or not p.is_file():
                continue
            yield p
            count += 1
            if count >= limit:
                return


def analyze_project(root: Path) -> dict:
    root = Path(root).resolve(strict=True)
    ext = Counter()
    py = {"files": 0, "lines": 0, "functions": 0, "classes": 0, "issues": 0, "errors": 0}
    problems = []
    for p in iter_files(root):
        try:
            size = p.stat().st_size
            ext[p.suffix.lower() or "(none)"] += 1
            if p.suffix.lower() != ".py" or size > MAX_BYTES:
                continue
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        py["files"] += 1
        py["lines"] += len(src.splitlines())
        try:
            tree = ast.parse(src, filename=str(p))
            py["functions"] += sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))
            py["classes"] += sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))
        except SyntaxError:
            pass
        for issue in analyze_source(src, str(p)):
            py["issues"] += 1
            py["errors"] += issue.severity == "error"
            if issue.severity != "info" and len(problems) < 200:
                problems.append((str(p.relative_to(root)), issue))
    return {"extensions": dict(ext), "python": py, "problems": problems}
