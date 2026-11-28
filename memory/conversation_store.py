"""Conversation history on disk (JSON). Saving only when enabled; export on demand."""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

_MAX_CONVERSATION_BYTES = 10 * 1024 * 1024
_CID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class ConversationStore:
    def __init__(self, directory: Path, get_settings):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.get_settings = get_settings

    @staticmethod
    def _validate_id(cid: str) -> str:
        if not isinstance(cid, str) or not _CID_RE.fullmatch(cid):
            raise ValueError("شناسهٔ گفتگو نامعتبر است")
        return cid

    @staticmethod
    def new_id() -> str:
        return time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:12]

    def save(self, cid: str, messages: list[dict]) -> bool:
        if not self.get_settings().get("save_conversations") or not messages:
            return False
        cid = self._validate_id(cid)
        safe_messages = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("user", "model"):
                raise ValueError("ساختار پیام گفتگو نامعتبر است")
            if not isinstance(message.get("text"), str):
                raise ValueError("متن پیام باید رشته باشد")
            safe_messages.append({"role": message["role"], "text": message["text"]})
        title = next((m["text"] for m in safe_messages if m["role"] == "user"), "گفتگو")[:40]
        data = {"id": cid, "title": title, "updated": time.time(), "messages": safe_messages}
        target = self.dir / f"{cid}.json"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{cid}.", suffix=".tmp", dir=self.dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
                f.flush()
                os.fsync(f.fileno())
            Path(tmp_name).replace(target)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return True

    def list(self) -> list[tuple[str, str]]:
        out = []
        for f in sorted(self.dir.glob("*.json"), reverse=True):
            if not _CID_RE.fullmatch(f.stem) or f.is_symlink():
                continue
            try:
                if f.stat().st_size > _MAX_CONVERSATION_BYTES:
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                if d.get("id") == f.stem:
                    out.append((f.stem, str(d.get("title", f.stem))[:200]))
            except (OSError, ValueError, TypeError):
                continue
        return out

    def load(self, cid: str) -> list[dict]:
        cid = self._validate_id(cid)
        path = self.dir / f"{cid}.json"
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size > _MAX_CONVERSATION_BYTES:
            raise ValueError("فایل گفتگو بیش از حد بزرگ است")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("id") != cid or not isinstance(data.get("messages"), list):
            raise ValueError("ساختار فایل گفتگو نامعتبر است")
        messages = data["messages"]
        for message in messages:
            if (not isinstance(message, dict)
                    or message.get("role") not in ("user", "model")
                    or not isinstance(message.get("text"), str)):
                raise ValueError("ساختار پیام گفتگو نامعتبر است")
        return messages

    @staticmethod
    def export(messages: list[dict], path: Path, fmt: str = "txt") -> Path:
        path = Path(path)
        if fmt == "json":
            path.write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            lines = [("کاربر" if m["role"] == "user" else "مدل") + ": " + m["text"] for m in messages]
            path.write_text("\n\n".join(lines), encoding="utf-8")
        return path
