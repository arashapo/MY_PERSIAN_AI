"""Text dataset: loads training files, tokenizes, serves small random batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core.tokenizer import PersianTokenizer

TEXT_SUFFIXES = {".txt", ".py", ".md"}


class TextDataset:
    def __init__(self, tok: PersianTokenizer, block_size: int, val_frac: float = 0.1):
        if not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if not 0 <= val_frac < 1:
            raise ValueError("val_frac must be between 0 and 1")
        self.tok, self.block, self.val_frac = tok, block_size, val_frac
        self.text = ""
        self.train = np.zeros(0, dtype=np.int32)
        self.val = np.zeros(0, dtype=np.int32)

    @staticmethod
    def read_dir(path: Path) -> str:
        path = Path(path)
        if not path.is_dir():
            raise NotADirectoryError(path)
        texts = []
        for f in sorted(path.iterdir()):
            if f.is_file() and not f.is_symlink() and f.suffix.lower() in TEXT_SUFFIXES:
                try:
                    texts.append(f.read_text(encoding="utf-8", errors="ignore"))
                except OSError:
                    continue
        return "\n".join(texts)

    def load_dir(self, path: Path) -> "TextDataset":
        return self.set_text(self.read_dir(path))

    def set_text(self, text: str) -> "TextDataset":
        self.text = str(text)
        ids = np.array(self.tok.encode(self.text), dtype=np.int32)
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
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        data = self.train if split == "train" else self.val
        if len(data) == 0:
            raise ValueError("no training data: add .txt, .py or .md files to datasets/training")
        need = self.block + 2
        if len(data) < need:
            data = np.tile(data, need // len(data) + 1)
        starts = rng.integers(0, len(data) - self.block - 1, batch_size)
        x = np.stack([data[s:s + self.block] for s in starts]).astype(np.int64)
        y = np.stack([data[s + 1:s + self.block + 1] for s in starts]).astype(np.int64)
        return x, y
