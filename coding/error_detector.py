"""Static checks for Python source via the ast module. It NEVER executes the code."""
from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass
class Issue:
    line: int
    severity: str  # error | warning | info
    message: str
    fix: tuple | None = None  # (line, old_text, new_text) - applied only after user approval


def analyze_source(src: str, filename: str = "<file>") -> list[Issue]:
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as e:
        return [Issue(e.lineno or 1, "error", f"خطای نحوی: {e.msg}")]
    issues: list[Issue] = []
    lines = src.splitlines()
    imported: dict[str, int] = {}
    used: set[str] = set()
    has_all = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imported[(a.asname or a.name).split(".")[0]] = n.lineno
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name != "*":
                    imported[a.asname or a.name] = n.lineno
        elif isinstance(n, ast.Name):
            used.add(n.id)
            if n.id == "__all__":
                has_all = True
        elif isinstance(n, ast.ExceptHandler) and n.type is None:
            ln = lines[n.lineno - 1] if n.lineno <= len(lines) else ""
            fix = (n.lineno, "except:", "except Exception:") if "except:" in ln else None
            issues.append(Issue(n.lineno, "warning", "except بدون نوع، خطاهای سیستمی را هم می‌گیرد", fix))
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in n.args.defaults + [d for d in n.args.kw_defaults if d is not None]:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    issues.append(Issue(n.lineno, "warning", f"آرگومان پیش‌فرض قابل‌تغییر در تابع {n.name}"))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("eval", "exec"):
            issues.append(Issue(n.lineno, "warning", f"استفادهٔ {n.func.id} می‌تواند ناامن باشد"))
    if not has_all:
        for name, ln in imported.items():
            if name not in used:
                issues.append(Issue(ln, "info", f"import بدون استفاده: {name}"))
    return sorted(issues, key=lambda i: i.line)
