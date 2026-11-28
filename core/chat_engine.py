"""Chat engine + system bootstrap. Order of answering:
1) memory commands, 2) answer from long-term memory if a strong match exists,
3) generation by the from-scratch language model (honest warning if barely trained)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import config
from core.language_model import LanguageModel
from core.reasoning import analyze
from coding.python_assistant import generate_python
from core.tokenizer import PersianTokenizer
from learning.checkpoint import CheckpointManager
from learning.dataset import TextDataset
from learning.optimizer import AdamW
from memory.conversation_store import ConversationStore
from memory.memory_manager import MemoryManager

MIN_TRAINED_STEPS = 100  # below this the model output is noise


@dataclass
class System:
    settings: dict
    tok: PersianTokenizer
    lm: LanguageModel
    opt: AdamW
    ckpt: CheckpointManager
    dataset: TextDataset
    memory: MemoryManager
    convs: ConversationStore
    engine: "ChatEngine" = field(default=None)
    log: object = None


def build_system() -> System:
    config.ensure_dirs()
    log = config.get_logger()
    settings = config.load_settings()
    train_text = TextDataset.read_dir(config.PATHS["training"])
    if config.TOKENIZER_FILE.exists():
        tok = PersianTokenizer.load(config.TOKENIZER_FILE)
    else:
        tok = PersianTokenizer()
        tok.train(train_text, vocab_size=config.DEFAULT_VOCAB_SIZE)
        tok.save(config.TOKENIZER_FILE)
    if config.MODEL_CONFIG_FILE.exists():
        cfg = json.loads(config.MODEL_CONFIG_FILE.read_text(encoding="utf-8"))
    else:
        cfg = dict(config.DEFAULT_MODEL_CFG)
        config.MODEL_CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    lm = LanguageModel(tok, cfg)
    opt = AdamW(lm.net.parameters(), lr=settings["learning_rate"])
    ckpt = CheckpointManager(config.PATHS["checkpoints"])
    try:
        meta = ckpt.load(lm.net, opt)
        if meta:
            lm.trained_steps = meta["step"]
    except Exception:
        log.exception("checkpoint load failed - starting from fresh weights")
    ds = TextDataset(tok, cfg["block_size"]).set_text(train_text)
    mem = MemoryManager(config.DB_FILE, lambda: settings)
    convs = ConversationStore(config.PATHS["conversations"], lambda: settings)
    s = System(settings, tok, lm, opt, ckpt, ds, mem, convs, log=log)
    s.engine = ChatEngine(s)
    return s


class ChatEngine:
    def __init__(self, system: System):
        self.s = system

    def reply(self, text: str) -> dict:
        s = self.s
        text = text.strip()
        s.memory.add_short("user", text)
        out = self._reply(text)
        s.memory.add_short("model", out["text"])
        return out

    def _reply(self, text: str) -> dict:
        s = self.s
        for prefix in ("به خاطر بسپار:", "به خاطر بسپار :", "یادت باشه:"):
            if text.startswith(prefix):
                fact = text[len(prefix):].strip()
                ok, info = s.memory.add_long(fact)
                msg = f"در حافظه ذخیره شد (شمارهٔ {info})." if ok else str(info)
                return {"text": msg, "source": "memory-command"}
        python_answer = generate_python(text)
        if python_answer is not None:
            return python_answer
        analysis = analyze(text, s.memory)
        best = max((m for p in analysis["parts"] for m in p["matches"]), key=lambda m: m[2], default=None)
        if best and best[2] >= 0.45:
            return {"text": f"طبق حافظه: {best[1]}", "source": "memory", "analysis": analysis}
        if s.lm.trained_steps < MIN_TRAINED_STEPS:
            return {"text": "مدل زبانی هنوز آموزش کافی ندارد (کمتر از %d گام). از دکمهٔ «شروع آموزش» "
                            "استفاده کنید؛ تا آن زمان فقط پاسخ‌های مبتنی بر حافظه کار می‌کنند." % MIN_TRAINED_STEPS,
                    "source": "system", "analysis": analysis}
        gen = s.lm.generate(f"کاربر: {text}\nمدل:", max_new_tokens=60, stop=("\nکاربر:", "\n\n"))
        return {"text": gen.strip() or "…", "source": "model", "analysis": analysis}
