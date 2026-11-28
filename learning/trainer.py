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
        B = int(self.settings.get("batch_size", 8))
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
                reason = "loss became NaN - not saved"
                save_final = False
                break
            self.opt.step(lr)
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


def learn_from_memory(lm, base_dataset, samples, ckpt, settings, steps=60, logger=None) -> dict:
    """Fine-tune on user-approved samples. Evaluates before/after and rolls back
    if general quality degrades or the new samples were not learned."""
    if not samples:
        return {"accepted": False, "reason": "no approved samples"}
    snapshot = [p.data.copy() for p in lm.net.parameters()]
    steps_before = lm.trained_steps
    ckpt.backup_latest()
    block = lm.cfg["block_size"]
    extra = TextDataset(lm.tok, block).set_text("\n".join(samples))
    before = {"base": evaluate(lm.net, base_dataset, "train")["loss"], "new": evaluate(lm.net, extra, "train")["loss"]}
    mixed = TextDataset(lm.tok, block).set_text(base_dataset.text + "\n" + "\n".join(samples * 3))
    st = dict(settings, learning_rate=5e-4)
    opt = AdamW(lm.net.parameters(), lr=5e-4)
    Trainer(lm, mixed, ckpt, opt, st, logger).run(steps, save_every=10 ** 9, backup=False, save_final=False)
    after = {"base": evaluate(lm.net, base_dataset, "train")["loss"], "new": evaluate(lm.net, extra, "train")["loss"]}
    ok = after["new"] < before["new"] and after["base"] <= before["base"] * 1.10
    if ok:
        ckpt.save(lm.net, opt, lm.trained_steps)
    else:
        for p, s in zip(lm.net.parameters(), snapshot):
            p.data[...] = s
        lm.trained_steps = steps_before
    return {"accepted": ok, "before": before, "after": after,
            "reason": "accepted" if ok else "rolled back to previous weights"}
