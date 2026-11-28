"""Text dataset: loads training files, tokenizes, serves small random batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core.tokenizer import PersianTokenizer

TEXT_SUFFIXES = {".txt", ".py", ".md"}


class TextDataset:
    def __init__(self, tok: PersianTokenizer, block_size: int, val_frac: float = 0.1):
        self.tok, self.block, self.val_frac = tok, block_size, val_frac
        self.text = ""
        self.train = np.zeros(0, dtype=np.int32)
        self.val = np.zeros(0, dtype=np.int32)

    @staticmethod
    def read_dir(path: Path) -> str:
        texts = []
        for f in sorted(Path(path).glob("*")):
            if f.is_file() and f.suffix.lower() in TEXT_SUFFIXES:
                texts.append(f.read_text(encoding="utf-8", errors="ignore"))
        return "\n".join(texts)

    def load_dir(self, path: Path) -> "TextDataset":
        return self.set_text(self.read_dir(path))

    def set_text(self, text: str) -> "TextDataset":
        self.text = text
        ids = np.array(self.tok.encode(text), dtype=np.int32)
        n_val = int(len(ids) * self.val_frac)
        if n_val >= self.block + 2:
            self.train, self.val = ids[:-n_val], ids[-n_val:]
        else:
            self.train, self.val = ids, ids
        return self

    @property
    def num_tokens(self) -> int:
        return int(len(self.train))

    def get_batch(self, split: str, batch_size: int, rng: np.random.Generator):
        data = self.train if split == "train" else self.val
        if len(data) == 0:
            raise ValueError("no training data: add .txt files to datasets/training")
        need = self.block + 2
        if len(data) < need:
            data = np.tile(data, need // len(data) + 1)
        starts = rng.integers(0, len(data) - self.block - 1, batch_size)
        x = np.stack([data[s:s + self.block] for s in starts]).astype(np.int64)
        y = np.stack([data[s + 1:s + self.block + 1] for s in starts]).astype(np.int64)
        return x, y
