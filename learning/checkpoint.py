"""Checkpoints: atomic save, resume, and timestamped backups. Nothing is ever deleted."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np


class CheckpointManager:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.latest = self.dir / "ckpt_latest.npz"

    def backup_latest(self) -> Path | None:
        """Copy the current latest checkpoint to a timestamped backup (never overwrites)."""
        if not self.latest.exists():
            return None
        meta = self.read_meta() or {}
        name = f"ckpt_backup_{time.strftime('%Y%m%d_%H%M%S')}_step{meta.get('step', 0)}.npz"
        dst = self.dir / name
        shutil.copy2(self.latest, dst)
        return dst

    def save(self, net, opt, step: int, extra: dict | None = None) -> Path:
        arrays = {"p." + n: p.data for n, p in net.named_parameters()}
        if opt is not None:
            arrays.update(opt.state_arrays())
        meta = {"step": int(step), "opt_t": int(opt.t) if opt else 0, **(extra or {})}
        arrays["meta"] = np.array(json.dumps(meta))
        tmp = self.dir / "ckpt_tmp.npz"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(self.latest)
        return self.latest

    def read_meta(self, path: Path | None = None) -> dict | None:
        path = Path(path) if path else self.latest
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))

    def load(self, net, opt=None, path: Path | None = None) -> dict | None:
        path = Path(path) if path else self.latest
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            for n, p in net.named_parameters():
                arr = z["p." + n]
                if arr.shape != p.data.shape:
                    raise ValueError(f"checkpoint shape mismatch for {n}")
                p.data[...] = arr
            meta = json.loads(str(z["meta"]))
            if opt is not None:
                opt.load_state({k: z[k] for k in z.files if k.startswith("o.")}, meta.get("opt_t", 0))
        return meta
