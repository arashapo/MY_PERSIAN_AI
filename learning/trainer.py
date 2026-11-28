"""Training loop: small batches, stop/resume, RAM guard, and memory-based learning
with before/after evaluation and automatic rollback."""
from __future__ import annotations

import math

import numpy as np

from config import free_ram_mb
from learning.dataset import TextDataset
from learning.evaluator import evaluate
from learning.optimizer import AdamW


class Trainer:
    def __init__(self, lm, dataset, ckpt, opt, settings: dict, logger=None):
        self.lm, self.dataset, self.ckpt, self.opt = lm, dataset, ckpt, opt
        self.settings, self.log = settings, logger

    def _lr(self, step, start, total):
        base = self.settings.get("learning_rate", 3e-3)
        warm = min(20, max(total // 10, 1))
        if step - start < warm:
            return base * (step - start + 1) / warm
        prog = (step - start) / max(total, 1)
        return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    def run(self, max_steps, stop_event=None, on_step=None, save_every=50,
            backup=True, save_final=True) -> dict:
        if not isinstance(max_steps, int) or max_steps < 0:
            raise ValueError("max_steps must be a non-negative integer")
        if not isinstance(save_every, int) or save_every < 1:
            raise ValueError("save_every must be a positive integer")
        B = int(self.settings.get("batch_size", 8))
        if B < 1:
            raise ValueError("batch_size must be positive")
        min_free = self.settings.get("min_free_ram_mb", 700)
        if backup:
            self.ckpt.backup_latest()
        start = self.lm.trained_steps
        rng = np.random.default_rng(start + 1)
        reason, last = "completed", float("nan")
        for i in range(max_steps):
            if stop_event is not None and stop_event.is_set():
                reason = "stopped by user"
                break
            fr = free_ram_mb()
            if fr is not None and fr < min_free:
                reason = "low memory - progress saved"
                break
            step = start + i
            lr = self._lr(step, start, max_steps)
            x, y = self.dataset.get_batch("train", B, rng)
            self.lm.net.zero_grad()
            loss = self.lm.loss_and_backward(x, y)
            if not math.isfinite(loss):
                reason = "loss became non-finite - not saved"
                save_final = False
                break
            try:
                self.opt.step(lr)
            except FloatingPointError:
                reason = "gradient became non-finite - not saved"
                save_final = False
                break
            self.lm.trained_steps = step + 1
            last = loss
            if on_step:
                on_step(step + 1, loss, lr)
            if (i + 1) % save_every == 0:
                self.ckpt.save(self.lm.net, self.opt, self.lm.trained_steps)
        if save_final:
            self.ckpt.save(self.lm.net, self.opt, self.lm.trained_steps)
        if self.log:
            self.log.info("training ended: %s step=%s loss=%s", reason, self.lm.trained_steps, last)
        return {"reason": reason, "step": self.lm.trained_steps, "loss": last}


def learn_from_memory(lm, base_dataset, samples, ckpt, settings, steps=60,
                      logger=None, optimizer=None) -> dict:
    """Fine-tune on user-approved samples using the main optimizer when supplied.

    Model and optimizer state are both restored if evaluation rejects the update
    or an exception occurs, so later training can safely resume.
    """
    if not samples:
        return {"accepted": False, "reason": "no approved samples"}

    params = lm.net.parameters()
    snapshot = [p.data.copy() for p in params]
    steps_before = lm.trained_steps
    opt = optimizer or AdamW(params, lr=5e-4)
    opt_snapshot = {
        "m": [v.copy() for v in opt.m],
        "v": [v.copy() for v in opt.v],
        "t": opt.t,
        "lr": opt.lr,
    }
    ckpt.backup_latest()

    def rollback():
        for p, saved in zip(params, snapshot):
            p.data[...] = saved
        lm.trained_steps = steps_before
        for dst, saved in zip(opt.m, opt_snapshot["m"]):
            dst[...] = saved
        for dst, saved in zip(opt.v, opt_snapshot["v"]):
            dst[...] = saved
        opt.t = opt_snapshot["t"]
        opt.lr = opt_snapshot["lr"]

    try:
        if not base_dataset.text.strip():
            raise ValueError("base training dataset is empty")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("memory-learning steps must be a positive integer")
        block = lm.cfg["block_size"]
        extra = TextDataset(lm.tok, block).set_text("\n".join(samples))
        before = {
            "base": evaluate(lm.net, base_dataset, "train")["loss"],
            "new": evaluate(lm.net, extra, "train")["loss"],
        }
        mixed = TextDataset(lm.tok, block).set_text(
            base_dataset.text + "\n" + "\n".join(samples * 3)
        )
        st = dict(settings, learning_rate=5e-4)
        opt.lr = 5e-4
        Trainer(lm, mixed, ckpt, opt, st, logger).run(
            steps, save_every=10 ** 9, backup=False, save_final=False
        )
        after = {
            "base": evaluate(lm.net, base_dataset, "train")["loss"],
            "new": evaluate(lm.net, extra, "train")["loss"],
        }
        ok = (math.isfinite(after["base"]) and math.isfinite(after["new"])
              and after["new"] < before["new"]
              and after["base"] <= before["base"] * 1.10)
        if not ok:
            rollback()
            reason = "rolled back to previous weights and optimizer state"
        else:
            ckpt.save(lm.net, opt, lm.trained_steps)
            reason = "accepted"
        opt.lr = opt_snapshot["lr"]
        return {"accepted": ok, "before": before, "after": after, "reason": reason}
    except Exception:
        rollback()
        raise
