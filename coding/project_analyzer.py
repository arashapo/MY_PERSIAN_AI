"""Project-level analysis: file counts, Python structure and issue totals."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from coding.code_reader import MAX_BYTES
from coding.error_detector import analyze_source

SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", "node_modules", ".idea", "dist", "build"}


def iter_files(root: Path, limit: int = 3000):
    n = 0
    for p in Path(root).rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file():
            yield p
            n += 1
            if n >= limit:
                return


def analyze_project(root: Path) -> dict:
    root = Path(root)
    ext = Counter()
    py = {"files": 0, "lines": 0, "functions": 0, "classes": 0, "issues": 0, "errors": 0}
    problems = []
    for p in iter_files(root):
        ext[p.suffix.lower() or "(none)"] += 1
        if p.suffix.lower() != ".py" or p.stat().st_size > MAX_BYTES:
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        py["files"] += 1
        py["lines"] += src.count("\n") + 1
        try:
            tree = ast.parse(src)
            py["functions"] += sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))
            py["classes"] += sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))
        except SyntaxError:
            pass
        for i in analyze_source(src, str(p)):
            py["issues"] += 1
            py["errors"] += i.severity == "error"
            if i.severity != "info" and len(problems) < 200:
                problems.append((str(p.relative_to(root)), i))
    return {"extensions": dict(ext), "python": py, "problems": problems}
