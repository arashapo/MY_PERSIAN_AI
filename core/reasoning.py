"""Rule-based analysis engine: splits a question into parts, looks each part up in memory,
compares what it finds and flags duplicates/possible conflicts. (Not neural reasoning.)"""
from __future__ import annotations

import re

from memory.retrieval import similarity

_SPLIT = re.compile(r"[؟?\n.!؛;]+|\s+و\s+(?=\S+\s+\S+\s+\S+)|\s+سپس\s+|\s+بعد\s+")


def decompose(question: str, max_parts: int = 6) -> list[str]:
    parts = [p.strip(" ،,") for p in _SPLIT.split(question) if p and p.strip(" ،,")]
    return parts[:max_parts] or [question.strip()]


def analyze(question: str, memory) -> dict:
    parts = []
    seen: dict[int, str] = {}
    for p in decompose(question):
        matches = memory.search(p, k=2)
        for mid, text, _ in matches:
            seen[mid] = text
        parts.append({"part": p, "matches": matches, "known": bool(matches)})
    ids = list(seen)
    conflicts = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            s = similarity(seen[ids[i]], seen[ids[j]])
            if s > 0.55:
                conflicts.append((ids[i], ids[j], round(s, 2)))
    known = sum(p["known"] for p in parts)
    summary = f"{len(parts)} بخش شناسایی شد؛ برای {known} بخش اطلاعات مرتبط در حافظه پیدا شد."
    if conflicts:
        summary += f" {len(conflicts)} مورد حافظهٔ مشابه/احتمالاً تکراری یا متناقض."
    return {"parts": parts, "conflicts": conflicts, "summary": summary}
