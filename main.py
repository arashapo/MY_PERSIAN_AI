"""MY PERSIAN AI (Mj) - entry point.

  python main.py              -> desktop GUI (PySide6)
  python main.py --cli        -> terminal chat
  python main.py --train 300  -> train 300 steps without GUI (resumable)
  python main.py --selftest   -> run the test-suite
"""
from __future__ import annotations

import argparse
import sys
import threading

from core.chat_engine import build_system


def run_cli(system):
    print("MY PERSIAN AI - برای خروج: exit")
    while True:
        try:
            t = input("شما: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if t in ("exit", "quit", "خروج"):
            break
        if t:
            print("مدل:", system.engine.reply(t)["text"])


def run_train(system, steps: int):
    from learning.trainer import Trainer
    stop = threading.Event()
    tr = Trainer(system.lm, system.dataset, system.ckpt, system.opt, system.settings, system.log)

    def show(step, loss, lr):
        if step % 20 == 0:
            print(f"step {step}  loss {loss:.3f}  lr {lr:.5f}")

    try:
        res = tr.run(steps, stop_event=stop, on_step=show)
    except KeyboardInterrupt:
        stop.set()
        res = {"reason": "interrupted"}
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--train", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        from tests.test_all import run_all
        sys.exit(run_all())
    system = build_system()
    if a.train:
        run_train(system, a.train)
        return
    if a.cli:
        run_cli(system)
        return
    try:
        from interface.main_window import run_gui
    except ImportError as e:
        print("PySide6 نصب نیست (pip install -r requirements.txt). حالت ترمینال اجرا می‌شود.", e)
        run_cli(system)
        return
    run_gui(system)


if __name__ == "__main__":
    main()
