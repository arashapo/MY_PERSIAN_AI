"""Chat engine + system bootstrap with Ollama-first responses and local fallback."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import config
from core.language_model import LanguageModel
from core.reasoning import analyze
from core.ollama_service import OllamaService, OllamaError
from core.plugin_manager import PluginManager, PluginError
from coding.python_assistant import generate_python
from core.tokenizer import PersianTokenizer
from learning.checkpoint import CheckpointManager
from learning.dataset import TextDataset
from learning.optimizer import AdamW
from memory.conversation_store import ConversationStore
from memory.memory_manager import MemoryManager

MIN_TRAINED_STEPS = 100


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
    plugins: PluginManager = None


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
    plugins = PluginManager(config.ROOT)
    plugins.load_enabled()
    s = System(settings, tok, lm, opt, ckpt, ds, mem, convs, log=log, plugins=plugins)
    s.engine = ChatEngine(s)
    return s


class ChatEngine:
    def __init__(self, system: System):
        self.s = system
        self.ollama = OllamaService(
            system.settings.get("ollama_url", config.DEFAULT_SETTINGS["ollama_url"]),
            system.settings.get("ollama_model", config.DEFAULT_SETTINGS["ollama_model"]),
        )

    def refresh_ollama(self) -> None:
        self.ollama = OllamaService(
            self.s.settings.get("ollama_url", config.DEFAULT_SETTINGS["ollama_url"]),
            self.s.settings.get("ollama_model", config.DEFAULT_SETTINGS["ollama_model"]),
        )

    def check_ollama(self) -> tuple[bool, str]:
        self.refresh_ollama()
        return self.ollama.check_connection()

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

        if text.startswith("/plugin "):
            command = text[len("/plugin "):].strip()
            try:
                name, _, raw_args = command.partition(" ")
                args = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(args, dict):
                    raise PluginError("آرگومان افزونه باید یک شیء JSON باشد")
                result = s.plugins.run_tool(name, args)
                return {"text": str(result), "source": "plugin"}
            except Exception as exc:
                return {"text": f"اجرای افزونه ناموفق بود: {exc}", "source": "plugin-error"}

        # Ollama is the primary answer engine. All calls remain on localhost.
        self.refresh_ollama()
        try:
            answer = self.ollama.chat(text)
            return {"text": answer, "source": "ollama"}
        except OllamaError as exc:
            if s.log:
                s.log.warning("Ollama unavailable; using local fallback: %s", exc)
            fallback = self._offline_reply(text)
            fallback["fallback_reason"] = str(exc)
            return fallback

    def _offline_reply(self, text: str) -> dict:
        s = self.s
        # Deterministic beginner Python templates remain available offline.
        python_answer = generate_python(text)
        if python_answer is not None:
            python_answer["source"] = "offline-python-template"
            return python_answer

        analysis = analyze(text, s.memory)
        best = max(
            (m for part in analysis["parts"] for m in part["matches"]),
            key=lambda match: match[2],
            default=None,
        )
        if best and best[2] >= 0.45:
            return {"text": f"طبق حافظه: {best[1]}",
                    "source": "offline-memory", "analysis": analysis}

        if s.lm.trained_steps >= MIN_TRAINED_STEPS:
            generated = s.lm.generate(
                f"کاربر: {text}\nمدل:", max_new_tokens=60,
                stop=("\nکاربر:", "\n\n"),
            )
            if generated.strip():
                return {"text": generated.strip(), "source": "offline-model",
                        "analysis": analysis}

        return {
            "text": (
                "اتصال Ollama برقرار نیست و مدل داخلی هنوز آموزش کافی برای پاسخ‌گویی "
                "قابل‌اعتماد ندارد. حافظه و ابزارهای داخلی همچنان در دسترس‌اند؛ "
                "برای پاسخ کامل‌تر، Ollama را دوباره متصل کنید."
            ),
            "source": "offline-limited",
            "analysis": analysis,
        }
