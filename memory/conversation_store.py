"""Conversation history on disk (JSON). Saving only when the user enabled it; export on demand."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


class ConversationStore:
    def __init__(self, directory: Path, get_settings):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.get_settings = get_settings

    @staticmethod
    def new_id() -> str:
        return time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]

    def save(self, cid: str, messages: list[dict]) -> bool:
        if not self.get_settings().get("save_conversations") or not messages:
            return False
        title = next((m["text"] for m in messages if m["role"] == "user"), "گفتگو")[:40]
        data = {"id": cid, "title": title, "updated": time.time(), "messages": messages}
        (self.dir / f"{cid}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return True

    def list(self) -> list[tuple[str, str]]:
        out = []
        for f in sorted(self.dir.glob("*.json"), reverse=True):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                out.append((d["id"], d.get("title", f.stem)))
            except Exception:
                continue
        return out

    def load(self, cid: str) -> list[dict]:
        return json.loads((self.dir / f"{cid}.json").read_text(encoding="utf-8"))["messages"]

    @staticmethod
    def export(messages: list[dict], path: Path, fmt: str = "txt") -> Path:
        path = Path(path)
        if fmt == "json":
            path.write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            lines = [("کاربر" if m["role"] == "user" else "مدل") + ": " + m["text"] for m in messages]
            path.write_text("\n\n".join(lines), encoding="utf-8")
        return path
