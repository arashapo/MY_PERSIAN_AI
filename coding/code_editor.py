"""Proposes and (only after explicit approval) applies edits. Always backs up first,
never deletes files, never executes code."""
from __future__ import annotations

import difflib
import shutil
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
        lines[line_no - 1] = lines[line_no - 1].replace(old, new, 1)
        return Proposal(p, text, "".join(lines))

    def apply(self, proposal: Proposal, approved: bool) -> Path:
        if approved is not True:
            raise PermissionError("اعمال تغییر بدون تأیید کاربر مجاز نیست")
        p = resolve_inside(self.root, proposal.path)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        bak = self.backup_dir / f"{p.name}.{time.strftime('%Y%m%d_%H%M%S')}.bak"
        shutil.copy2(p, bak)
        p.write_text(proposal.new, encoding="utf-8")
        return bak
