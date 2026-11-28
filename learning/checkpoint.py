"""Atomic checkpoints with complete validation, resume, and timestamped backups."""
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
        if not self.latest.exists():
            return None
        meta = self.read_meta() or {}
        name = f"ckpt_backup_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}_step{meta.get('step', 0)}.npz"
        dst = self.dir / name
        shutil.copy2(self.latest, dst)
        return dst

    def save(self, net, opt, step: int, extra: dict | None = None) -> Path:
        if not isinstance(step, int) or step < 0:
            raise ValueError("checkpoint step must be a non-negative integer")
        arrays = {}
        for name, param in net.named_parameters():
            if not np.isfinite(param.data).all():
                raise FloatingPointError(f"non-finite parameter: {name}")
            arrays["p." + name] = param.data
        if opt is not None:
            arrays.update(opt.state_arrays())
        meta = dict(extra or {})
        meta.update({"step": step, "opt_t": int(opt.t) if opt else 0, "format_version": 2})
        arrays["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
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
            meta = json.loads(str(z["meta"]))
        if not isinstance(meta, dict) or not isinstance(meta.get("step"), int) or meta["step"] < 0:
            raise ValueError("invalid checkpoint metadata")
        return meta

    def load(self, net, opt=None, path: Path | None = None) -> dict | None:
        """Validate all arrays before mutating model or optimizer state.

        Legacy model-only checkpoints remain loadable; optimizer state is reset
        only when the checkpoint contains none of the optimizer arrays.
        """
        path = Path(path) if path else self.latest
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as z:
            if "meta" not in z.files:
                raise ValueError("checkpoint metadata is missing")
            meta = json.loads(str(z["meta"]))
            if (not isinstance(meta, dict) or not isinstance(meta.get("step"), int)
                    or meta["step"] < 0):
                raise ValueError("checkpoint metadata is invalid")
            params = list(net.named_parameters())
            loaded_params = []
            for name, param in params:
                key = "p." + name
                if key not in z.files:
                    raise ValueError(f"checkpoint missing parameter: {name}")
                arr = z[key]
                if arr.shape != param.data.shape or not np.isfinite(arr).all():
                    raise ValueError(f"checkpoint parameter is invalid: {name}")
                loaded_params.append(arr.copy())

            optimizer_state = {}
            reset_optimizer = False
            if opt is not None:
                keys = [k for k in z.files if k.startswith("o.")]
                if not keys:  # compatible with older model-only checkpoints
                    reset_optimizer = True
                else:
                    expected = 2 * len(opt.params)
                    if len(keys) != expected:
                        raise ValueError("checkpoint optimizer state is incomplete")
                    for i, (m, v) in enumerate(zip(opt.m, opt.v)):
                        km, kv = f"o.m.{i}", f"o.v.{i}"
                        if km not in z.files or kv not in z.files:
                            raise ValueError(f"checkpoint missing optimizer state: {i}")
                        sm, sv = z[km], z[kv]
                        if (sm.shape != m.shape or sv.shape != v.shape
                                or not np.isfinite(sm).all() or not np.isfinite(sv).all()):
                            raise ValueError(f"checkpoint optimizer state is invalid: {i}")
                        optimizer_state[km], optimizer_state[kv] = sm.copy(), sv.copy()
                    opt_t = meta.get("opt_t", 0)
                    if not isinstance(opt_t, int) or opt_t < 0:
                        raise ValueError("checkpoint optimizer step is invalid")

        for (_, param), arr in zip(params, loaded_params):
            param.data[...] = arr
        if opt is not None:
            if reset_optimizer:
                for m, v in zip(opt.m, opt.v):
                    m.fill(0)
                    v.fill(0)
                opt.t = 0
            else:
                opt.load_state(optimizer_state, meta.get("opt_t", 0))
        return meta
