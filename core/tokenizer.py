"""Persian-aware BPE tokenizer, written from scratch (no external libraries)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD, UNK, BOS, EOS = range(4)

_CHAR_MAP = {
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "أ": "ا", "إ": "ا", "ؤ": "و",
    "ـ": "", "‏": "", "‎": "", "﻿": "",
}
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
_DIACRITICS = re.compile("[ً-ٰٟ]")
# GPT-2 style: a word keeps its leading space; punctuation and newline are separate pieces.
_PRETOK = re.compile(r" ?[\w‌]+| ?[^\w\s]|\n|\s", re.UNICODE)

_BASE_CHARS = (
    "اآبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیئءؤ"
    "۰۱۲۳۴۵۶۷۸۹،؛؟«»‌\n"
    + "".join(chr(c) for c in range(32, 127))
)


def normalize(text: str) -> str:
    text = text.translate(_DIGITS)
    text = _DIACRITICS.sub("", text)
    for a, b in _CHAR_MAP.items():
        text = text.replace(a, b)
    return text.replace("\r\n", "\n").replace("\r", "\n")


class PersianTokenizer:
    def __init__(self):
        self.vocab: list[str] = list(SPECIALS) + sorted(set(_BASE_CHARS))
        self.merges: list[tuple[str, str]] = []
        self._rebuild()

    def _rebuild(self):
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._cache: dict[str, list[str]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ---- training -------------------------------------------------------
    def train(self, text: str, vocab_size: int = 700, min_freq: int = 2) -> None:
        text = normalize(text)
        words = Counter(_PRETOK.findall(text))
        chars = {c for w in words for c in w}
        for c in sorted(chars):
            if c not in self.tok2id:
                self.vocab.append(c)
        self.merges = []
        seqs = {w: list(w) for w in words}
        while len(self.vocab) < vocab_size:
            pairs: Counter = Counter()
            for w, f in words.items():
                s = seqs[w]
                for a, b in zip(s, s[1:]):
                    pairs[(a, b)] += f
            if not pairs:
                break
            (a, b), cnt = pairs.most_common(1)[0]
            if cnt < min_freq:
                break
            self.merges.append((a, b))
            self.vocab.append(a + b)
            for w, s in seqs.items():
                i, out = 0, []
                while i < len(s):
                    if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                        out.append(a + b)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                seqs[w] = out
        self._rebuild()

    # ---- encode / decode ------------------------------------------------
    def _bpe(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        self._cache[word] = parts
        return parts

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [BOS] if add_bos else []
        for piece in _PRETOK.findall(normalize(text)):
            for tok in self._bpe(piece):
                ids.append(self.tok2id.get(tok, UNK))
        if add_eos:
            ids.append(EOS)
        return ids

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids if i >= len(SPECIALS) and i < len(self.vocab))

    # ---- persistence ----------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps({"vocab": self.vocab, "merges": self.merges}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "PersianTokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        t = cls()
        t.vocab = d["vocab"]
        t.merges = [tuple(m) for m in d["merges"]]
        t._rebuild()
        return t
