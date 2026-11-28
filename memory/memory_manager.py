"""Short-term and long-term memory with serialized SQLite access and privacy checks."""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

from core.tokenizer import normalize
from memory.retrieval import Retriever

_SENSITIVE = [re.compile(p, re.I) for p in [
    r"رمز", r"پسورد", r"گذرواژه", r"pass(word|wd)?", r"api[_ -]?key", r"secret", r"token", r"cvv",
    r"شماره کارت", r"کد ملی", r"\b\d{16}\b", r"\b\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}\b",
    r"\b\d{10}\b", r"[\w.+-]+@[\w-]+\.[\w.]+",
]]


def is_sensitive(text: str) -> bool:
    t = normalize(str(text)).translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"))
    return any(p.search(t) for p in _SENSITIVE)


class MemoryManager:
    def __init__(self, db_path: Path, get_settings):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "text TEXT NOT NULL, tags TEXT DEFAULT '', created REAL, "
            "sensitive INTEGER DEFAULT 0, train_ok INTEGER DEFAULT 0)"
        )
        self.db.commit()
        self.get_settings = get_settings
        self.short: deque = deque(maxlen=20)
        self.retriever = Retriever()
        self._lock = threading.RLock()

    def add_short(self, role: str, text: str):
        with self._lock:
            self.short.append((role, text))

    def clear_short(self):
        with self._lock:
            self.short.clear()

    def add_long(self, text: str, tags: str = "", allow_sensitive: bool = False):
        if not isinstance(text, str) or not text.strip():
            return False, "متن خالی است"
        if not self.get_settings().get("long_term_memory_enabled"):
            return False, "ذخیره حافظه بلندمدت در تنظیمات غیرفعال است"
        sens = is_sensitive(text)
        if sens and not allow_sensitive:
            return False, "متن شامل اطلاعات حساس است؛ بدون اجازه صریح ذخیره نمی‌شود"
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO memories(text,tags,created,sensitive,train_ok) VALUES (?,?,?,?,0)",
                (text.strip(), str(tags), time.time(), int(sens)),
            )
            self.db.commit()
            return True, cur.lastrowid

    def list_all(self):
        with self._lock:
            return self.db.execute(
                "SELECT id,text,tags,sensitive,train_ok FROM memories ORDER BY id"
            ).fetchall()

    def update(self, mem_id: int, text: str) -> bool:
        if not isinstance(text, str) or not text.strip():
            return False
        sens = int(is_sensitive(text))
        with self._lock:
            cur = self.db.execute(
                "UPDATE memories SET text=?, sensitive=?, train_ok=CASE WHEN ?=1 THEN 0 ELSE train_ok END WHERE id=?",
                (text.strip(), sens, sens, mem_id),
            )
            self.db.commit()
            return cur.rowcount > 0

    def delete(self, mem_id: int) -> bool:
        with self._lock:
            cur = self.db.execute("DELETE FROM memories WHERE id=?", (mem_id,))
            self.db.commit()
            return cur.rowcount > 0

    def set_training_approval(self, mem_id: int, approved: bool):
        with self._lock:
            row = self.db.execute("SELECT text FROM memories WHERE id=?", (mem_id,)).fetchone()
            if not row:
                return False, "یافت نشد"
            if approved and is_sensitive(row[0]):
                return False, "اطلاعات حساس هرگز وارد آموزش نمی‌شود"
            self.db.execute("UPDATE memories SET train_ok=? WHERE id=?", (int(bool(approved)), mem_id))
            self.db.commit()
            return True, "ok"

    def training_samples(self) -> list[str]:
        with self._lock:
            rows = self.db.execute(
                "SELECT text FROM memories WHERE train_ok=1 AND sensitive=0"
            ).fetchall()
        return [r[0] for r in rows if not is_sensitive(r[0])]

    def search(self, query: str, k: int = 3, min_score: float = 0.2):
        items = [(r[0], r[1]) for r in self.list_all()]
        return self.retriever.search(query, items, k=k, min_score=min_score)

    def close(self):
        with self._lock:
            self.db.close()
