"""Checkpoints: atomic save, resume, and timestamped backups. Nothing is ever deleted."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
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
        name = f"ckpt_backup_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}_step{meta.get('step', 0)}.npz"
        dst = self.dir / name
        shutil.copy2(self.latest, dst)
        return dst

    def save(self, net, opt, step: int, extra: dict | None = None) -> Path:
        arrays = {"p." + n: p.data for n, p in net.named_parameters()}
        if opt is not None:
            arrays.update(opt.state_arrays())
        meta = {"step": int(step), "opt_t": int(opt.t) if opt else 0, **(extra or {})}
        arrays["meta"] = np.array(json.dumps(meta))
        fd, tmp_name = tempfile.mkstemp(prefix="ckpt_", suffix=".npz.tmp", dir=self.dir)
        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, **arrays)
                f.flush()
                os.fsync(f.fileno())
            Path(tmp_name).replace(self.latest)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return self.latest

    def read_meta(self, path: Path | None = None) -> dict | None:
        path = Path(path) if path else self.latest
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))

    def load(self, net, opt=None, path: Path | None = None) -> dict | None:
        """Validate the complete checkpoint before mutating model or optimizer state."""
        path = Path(path) if path else self.latest
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            params = list(net.named_parameters())
            loaded_params = []
            for name, param in params:
                key = "p." + name
                if key not in z.files:
                    raise ValueError(f"checkpoint missing parameter: {name}")
                arr = z[key]
                if arr.shape != param.data.shape:
                    raise ValueError(f"checkpoint shape mismatch for {name}")
                loaded_params.append(arr.copy())

            optimizer_state = {}
            if opt is not None:
                for i, (m, v) in enumerate(zip(opt.m, opt.v)):
                    km, kv = f"o.m.{i}", f"o.v.{i}"
                    if km not in z.files or kv not in z.files:
                        raise ValueError(f"checkpoint missing optimizer state: {i}")
                    sm, sv = z[km], z[kv]
                    if sm.shape != m.shape or sv.shape != v.shape:
                        raise ValueError(f"checkpoint optimizer shape mismatch: {i}")
                    optimizer_state[km] = sm.copy()
                    optimizer_state[kv] = sv.copy()

        for (_, param), arr in zip(params, loaded_params):
            param.data[...] = arr
        if opt is not None:
            opt.load_state(optimizer_state, int(meta.get("opt_t", 0)))
        return meta
