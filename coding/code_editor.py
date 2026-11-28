"""Proposes and (only after explicit approval) applies edits. Always backs up first,
never deletes files, never executes code."""
from __future__ import annotations

import difflib
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from coding.code_reader import resolve_inside


@dataclass
class Proposal:
    path: Path
    old: str
    new: str

    @property
    def diff(self) -> str:
        return "".join(difflib.unified_diff(
            self.old.splitlines(True), self.new.splitlines(True), "قبل", "بعد"))


class CodeEditor:
    def __init__(self, root: Path, backup_dir: Path):
        self.root, self.backup_dir = Path(root), Path(backup_dir)

    def propose(self, path: Path, new_text: str) -> Proposal:
        p = resolve_inside(self.root, path)
        return Proposal(p, p.read_text(encoding="utf-8", errors="replace"), new_text)

    def propose_line_fix(self, path: Path, fix: tuple) -> Proposal:
        line_no, old, new = fix
        p = resolve_inside(self.root, path)
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines(True)
        if line_no < 1 or line_no > len(lines) or old not in lines[line_no - 1]:
            raise ValueError("محتوای فایل با پیشنهاد اصلاح مطابقت ندارد")
        lines[line_no - 1] = lines[line_no - 1].replace(old, new, 1)
        return Proposal(p, text, "".join(lines))

    def apply(self, proposal: Proposal, approved: bool) -> Path:
        if approved is not True:
            raise PermissionError("اعمال تغییر بدون تأیید کاربر مجاز نیست")
        p = resolve_inside(self.root, proposal.path)
        if not p.is_file():
            raise FileNotFoundError(p)
        current = p.read_text(encoding="utf-8", errors="replace")
        if current != proposal.old:
            raise RuntimeError("فایل پس از تهیه پیشنهاد تغییر کرده است؛ پیشنهاد را دوباره بسازید")

        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
        bak = self.backup_dir / f"{p.name}.{stamp}.bak"
        shutil.copy2(p, bak)

        fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=p.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write(proposal.new)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, stat.S_IMODE(p.stat().st_mode))
            os.replace(tmp, p)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            finally:
                raise
        return bak
