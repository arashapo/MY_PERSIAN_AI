"""Self-tests. Run: python main.py --selftest   (or: python -m tests.test_all)"""
from __future__ import annotations

import sys
import tempfile
import threading
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.neural_network as nn  # noqa: E402
from core.neural_network import cross_entropy  # noqa: E402
from core.tokenizer import PersianTokenizer, normalize  # noqa: E402

CORPUS = (ROOT / "datasets" / "training" / "sample_fa.txt").read_text(encoding="utf-8")


def test_tokenizer():
    t = PersianTokenizer()
    t.train(CORPUS, vocab_size=400)
    s = "سلام! چطور می‌توانم کمکتان کنم؟ عدد ۱۲۳"
    assert t.decode(t.encode(s)) == normalize(s)
    assert normalize("كيك") == "کیک"                      # Arabic -> Persian letters
    assert len(t.encode(CORPUS)) < len(CORPUS)             # BPE compresses
    with tempfile.TemporaryDirectory() as d:
        t.save(Path(d) / "t.json")
        t2 = PersianTokenizer.load(Path(d) / "t.json")
        assert t2.encode(s) == t.encode(s)


def test_gradients():
    """Numerical gradient check of the whole Transformer (float64)."""
    from core.transformer import Transformer
    old = nn.DTYPE
    nn.DTYPE = np.float64
    try:
        net = Transformer(11, 6, 2, 2, 8, seed=3)
        rng = np.random.default_rng(0)
        x = rng.integers(0, 11, (2, 6))
        y = rng.integers(0, 11, (2, 6))
        net.zero_grad()
        loss, d = cross_entropy(net.forward(x), y)
        net.backward(d)
        worst = 0.0
        for name, p in net.named_parameters():
            flat = p.data.reshape(-1)
            g = p.grad.reshape(-1)
            for i in rng.choice(flat.size, min(4, flat.size), replace=False):
                orig = flat[i]
                flat[i] = orig + 1e-5
                lp, _ = cross_entropy(net.forward(x), y)
                flat[i] = orig - 1e-5
                lm, _ = cross_entropy(net.forward(x), y)
                flat[i] = orig
                num = (lp - lm) / 2e-5
                err = abs(num - g[i]) / max(1e-7, abs(num) + abs(g[i]))
                worst = max(worst, err)
                assert err < 1e-4, f"gradient mismatch in {name}[{i}]: {num} vs {g[i]}"
        print(f"   worst relative gradient error: {worst:.2e}")
    finally:
        nn.DTYPE = old


def _small_lm():
    from core.language_model import LanguageModel
    tok = PersianTokenizer()
    tok.train(CORPUS, vocab_size=400)
    lm = LanguageModel(tok, {"block_size": 32, "n_layer": 2, "n_head": 4, "n_embd": 48})
    return tok, lm


def test_training_resume_and_rollback():
    from learning.checkpoint import CheckpointManager
    from learning.dataset import TextDataset
    from learning.evaluator import evaluate
    from learning.optimizer import AdamW
    from learning.trainer import Trainer, learn_from_memory
    tok, lm = _small_lm()
    ds = TextDataset(tok, 32).set_text(CORPUS)
    st = {"batch_size": 8, "learning_rate": 3e-3, "min_free_ram_mb": 1}
    with tempfile.TemporaryDirectory() as d:
        ck = CheckpointManager(Path(d))
        opt = AdamW(lm.net.parameters())
        before = evaluate(lm.net, ds, "train")["loss"]
        res = Trainer(lm, ds, ck, opt, st).run(150)
        after = evaluate(lm.net, ds, "train")["loss"]
        print(f"   train loss {before:.2f} -> {after:.2f} ({res['reason']})")
        assert after < before - 0.5, "loss should drop clearly"
        # stop + resume
        stop = threading.Event()
        stop.set()
        assert Trainer(lm, ds, ck, opt, st).run(10, stop_event=stop)["reason"] == "stopped by user"
        tok2, lm2 = _small_lm()
        opt2 = AdamW(lm2.net.parameters())
        meta = ck.load(lm2.net, opt2)
        assert meta["step"] == 150 and opt2.t == opt.t
        assert abs(evaluate(lm2.net, ds, "train")["loss"] - after) < 1e-4
        assert any(Path(d).glob("ckpt_backup_*")), "a backup of previous weights must exist"
        # RAM guard
        res = Trainer(lm2, ds, ck, opt2, dict(st, min_free_ram_mb=10 ** 9)).run(5)
        assert "low memory" in res["reason"]
        # memory learning with evaluation
        rep = learn_from_memory(lm2, ds, ["کاربر: رنگ مورد علاقه من آبی است\nمدل: رنگ مورد علاقهٔ شما آبی است"],
                                ck, st, steps=40)
        print("   learn_from_memory:", rep["reason"], {k: round(v, 2) for k, v in rep["after"].items()})
        assert "accepted" in rep and "before" in rep and "after" in rep


def test_generation():
    tok, lm = _small_lm()
    out = lm.generate("کاربر: سلام\nمدل:", max_new_tokens=10, rng=np.random.default_rng(1))
    assert isinstance(out, str)


def test_memory_privacy():
    from memory.memory_manager import MemoryManager, is_sensitive
    s = {"long_term_memory_enabled": False}
    with tempfile.TemporaryDirectory() as d:
        m = MemoryManager(Path(d) / "m.db", lambda: s)
        assert m.add_long("من پزشک هستم")[0] is False          # disabled by default
        s["long_term_memory_enabled"] = True
        ok, mid = m.add_long("اسم گربهٔ من پیشی است")
        assert ok
        assert not m.add_long("رمز عبور من 1234 است")[0]       # sensitive blocked
        assert is_sensitive("کد ملی ۱۲۳۴۵۶۷۸۹۰")
        ok, sid = m.add_long("password: abc", allow_sensitive=True)
        assert ok and m.set_training_approval(sid, True)[0] is False   # never trainable
        assert m.set_training_approval(mid, True)[0]
        assert m.training_samples() == ["اسم گربهٔ من پیشی است"]
        assert m.update(mid, "اسم گربهٔ من میمی است")
        r = m.search("اسم گربه چیست")
        assert r and "میمی" in r[0][1]
        assert m.delete(mid) and not m.search("گربه")


def test_reasoning_and_chat():
    from core.reasoning import analyze, decompose
    from memory.memory_manager import MemoryManager
    assert len(decompose("پایتخت ایران کجاست؟ و جمعیتش چقدر است؟")) == 2
    s = {"long_term_memory_enabled": True}
    with tempfile.TemporaryDirectory() as d:
        m = MemoryManager(Path(d) / "m.db", lambda: s)
        m.add_long("جلسهٔ هفتگی تیم روز سه‌شنبه ساعت ۱۰ است")
        a = analyze("جلسه هفتگی تیم چه روزی است؟", m)
        assert a["parts"][0]["known"]


def test_coding_tools():
    from coding.code_editor import CodeEditor
    from coding.error_detector import analyze_source
    from coding.project_analyzer import analyze_project
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        f = root / "a.py"
        f.write_text("import os\ntry:\n    x = 1\nexcept:\n    pass\n", encoding="utf-8")
        (root / "bad.py").write_text("def f(:\n", encoding="utf-8")
        issues = analyze_source(f.read_text())
        assert any("except" in i.message for i in issues) and any("os" in i.message for i in issues)
        assert analyze_source("def f(:")[0].severity == "error"
        rep = analyze_project(root)
        assert rep["python"]["files"] == 2 and rep["python"]["errors"] == 1
        ed = CodeEditor(root, root / "bk")
        fix = next(i.fix for i in issues if i.fix)
        prop = ed.propose_line_fix(f, fix)
        assert "except Exception:" in prop.new and "قبل" in prop.diff
        try:
            ed.apply(prop, approved=False)
            raise AssertionError("must require approval")
        except PermissionError:
            pass
        assert "except:" in f.read_text()                       # untouched without approval
        bak = ed.apply(prop, approved=True)
        assert bak.exists() and "except Exception:" in f.read_text()
        try:
            ed.propose(Path("/etc/passwd"), "x")
            raise AssertionError("must block paths outside the project")
        except PermissionError:
            pass



def test_persian_python_assistant():
    from coding.python_assistant import generate_python
    cases = [
        ("برنامه‌ای بنویس که دو عدد را بگیرد و جمع کند", "result = a + b"),
        ("یک برنامه برای تشخیص زوج یا فرد بودن عدد بنویس", "number % 2 == 0"),
        ("کد محاسبه فاکتوریل را بنویس", "result *= i"),
        ("برنامه‌ای برای خواندن فایل متنی بساز", "read_text(encoding=\"utf-8\")"),
        ("یک ماشین حساب ساده بساز", "operator == \"+\""),
    ]
    for request, expected in cases:
        result = generate_python(request)
        assert result and result["source"] == "python-template"
        assert expected in result["code"], (request, result)
    assert generate_python("امروز هوا خوب است") is None


def test_hardening_regressions():
    from learning.checkpoint import CheckpointManager
    from learning.dataset import TextDataset
    from learning.optimizer import AdamW
    from coding.code_reader import read_file
    from memory.conversation_store import ConversationStore

    tok, lm = _small_lm()
    original_forward = lm.net.forward
    def eos_logits(x):
        out = np.full((x.shape[0], x.shape[1], tok.vocab_size), -10.0, dtype=np.float32)
        out[:, :, 3] = 10.0
        return out
    lm.net.forward = eos_logits
    assert lm.generate("سلام", max_new_tokens=10, temperature=0) == ""
    lm.net.forward = original_forward

    empty = TextDataset(tok, 16).set_text("")
    try:
        empty.get_batch("train", 2, np.random.default_rng(0))
        raise AssertionError("empty dataset must fail")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        project = root / "project"
        project.mkdir()
        file = project / "hello.txt"
        file.write_text("سلام", encoding="utf-8")
        assert read_file(project, file) == "سلام"
        try:
            read_file(project, root / "outside.txt")
            raise AssertionError("outside paths must fail")
        except (PermissionError, FileNotFoundError):
            pass

        store = ConversationStore(root / "conversations", lambda: {"save_conversations": True})
        try:
            store.load("../outside")
            raise AssertionError("conversation path traversal must fail")
        except ValueError:
            pass
        cid = store.new_id()
        assert store.save(cid, [{"role": "user", "text": "سلام"}])
        assert store.load(cid)[0]["text"] == "سلام"

        ck = CheckpointManager(root / "ckpt")
        opt = AdamW(lm.net.parameters())
        ck.save(lm.net, None, 7)
        opt.t = 9
        for m in opt.m:
            m.fill(1)
        meta = ck.load(lm.net, opt)
        assert meta["step"] == 7 and opt.t == 0
        assert all(np.all(m == 0) for m in opt.m)

    opt = AdamW(lm.net.parameters())
    lm.net.parameters()[0].grad.flat[0] = np.nan
    try:
        opt.step()
        raise AssertionError("non-finite gradients must be rejected")
    except FloatingPointError:
        pass
    assert opt.t == 0


def test_stale_code_proposal_is_rejected():
    from coding.code_editor import CodeEditor
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        f = root / "sample.py"
        f.write_text("value = 1\\n", encoding="utf-8")
        editor = CodeEditor(root, root / "backups")
        proposal = editor.propose(f, "value = 2\\n")
        f.write_text("value = 3\\n", encoding="utf-8")
        try:
            editor.apply(proposal, approved=True)
            raise AssertionError("stale proposal must not overwrite newer content")
        except RuntimeError:
            pass
        assert f.read_text(encoding="utf-8") == "value = 3\\n"


def run_all() -> int:
    from tests import test_python_agent
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    tests += [v for k, v in sorted(vars(test_python_agent).items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception:
            failed += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run_all())
