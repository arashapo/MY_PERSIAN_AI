"""Extensible plugin manager for MY PERSIAN AI.

Plugin package format:
  plugin-folder/
    manifest.json
    main.py

manifest.json requires: name, version, entrypoint (default main.py).
A plugin's entrypoint may expose register(api). Plugins execute with the
application's Python privileges; this manager is not a security sandbox.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable


class PluginError(RuntimeError):
    pass


class PluginAPI:
    def __init__(self):
        self.tools: dict[str, dict] = {}

    def register_tool(self, name: str, callback: Callable, description: str = ""):
        name = str(name).strip()
        if not name or not name.replace("_", "").isalnum():
            raise PluginError("نام ابزار نامعتبر است")
        if not callable(callback):
            raise PluginError("ابزار باید تابع قابل اجرا باشد")
        self.tools[name] = {
            "callback": callback,
            "description": str(description),
        }


class PluginManager:
    def __init__(self, root: Path):
        self.root = Path(root) / "plugins"
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_file = self.root / "plugins_state.json"
        self.api = PluginAPI()
        self.loaded: dict[str, object] = {}
        self.errors: dict[str, str] = {}
        self._state = self._read_state()

    def _read_state(self):
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_state(self):
        self.state_file.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _manifest(self, folder: Path):
        path = folder / "manifest.json"
        if not path.is_file():
            raise PluginError("manifest.json پیدا نشد")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise PluginError("ساختار manifest نامعتبر است")
        for key in ("name", "version"):
            if not str(data.get(key, "")).strip():
                raise PluginError(f"فیلد {key} در manifest الزامی است")
        entry = str(data.get("entrypoint", "main.py"))
        if Path(entry).name != entry or not entry.endswith(".py"):
            raise PluginError("entrypoint باید نام یک فایل Python در همان پوشه باشد")
        if not (folder / entry).is_file():
            raise PluginError("فایل entrypoint پیدا نشد")
        return data

    def list_plugins(self):
        items = []
        for folder in sorted(self.root.iterdir()):
            if not folder.is_dir() or folder.name.startswith("_"):
                continue
            try:
                meta = self._manifest(folder)
                items.append({
                    "id": folder.name,
                    "name": str(meta["name"]),
                    "version": str(meta["version"]),
                    "description": str(meta.get("description", "")),
                    "enabled": bool(self._state.get(folder.name, False)),
                    "error": self.errors.get(folder.name, ""),
                })
            except Exception as exc:
                items.append({
                    "id": folder.name, "name": folder.name, "version": "?",
                    "description": "افزونه نامعتبر", "enabled": False, "error": str(exc),
                })
        return items

    def install_zip(self, archive_path: str):
        archive = Path(archive_path)
        if archive.suffix.lower() != ".zip" or not archive.is_file():
            raise PluginError("فقط بسته ZIP افزونه پذیرفته می‌شود")
        with zipfile.ZipFile(archive) as zf:
            files = [i for i in zf.infolist() if not i.is_dir()]
            if len(files) > 100:
                raise PluginError("بسته بیش از ۱۰۰ فایل دارد")
            names = []
            for info in files:
                item = PurePosixPath(info.filename)
                if item.is_absolute() or ".." in item.parts or not item.parts:
                    raise PluginError("مسیر ناامن در بسته افزونه")
                if not (info.filename.endswith(".py") or info.filename.endswith(".json")
                        or info.filename.endswith(".md") or info.filename.endswith(".txt")):
                    raise PluginError("در نسخه فعلی فقط فایل‌های py/json/md/txt مجازند")
                names.append(item)
            manifests = [p for p in names if p.name == "manifest.json"]
            if len(manifests) != 1:
                raise PluginError("بسته باید دقیقاً یک manifest.json داشته باشد")
            root_prefix = manifests[0].parent
            if any(p.parent != root_prefix for p in names):
                raise PluginError("ساختار بسته باید تک‌پوشه‌ای و ساده باشد")
            folder_name = Path(archive.stem).name
            if not folder_name.replace("_", "").replace("-", "").isalnum():
                raise PluginError("نام بسته نامعتبر است")
            target = self.root / folder_name
            if target.exists():
                raise PluginError("افزونه‌ای با این نام قبلاً نصب شده است")
            target.mkdir(parents=True)
            try:
                for info, item in zip(files, names):
                    relative = Path(*item.parts[len(root_prefix.parts):])
                    if not relative.parts:
                        continue
                    dest = target / relative
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                self._manifest(target)
            except Exception:
                shutil.rmtree(target, ignore_errors=True)
                raise
        self._state[folder_name] = False
        self._write_state()
        return folder_name

    def set_enabled(self, plugin_id: str, enabled: bool):
        folder = self.root / plugin_id
        if not folder.is_dir() or folder.parent != self.root:
            raise PluginError("افزونه پیدا نشد")
        if enabled:
            self._load(folder)
        else:
            self._unload(plugin_id)
        self._state[plugin_id] = bool(enabled)
        self._write_state()

    def _load(self, folder: Path):
        plugin_id = folder.name
        if plugin_id in self.loaded:
            return
        meta = self._manifest(folder)
        module_path = folder / meta.get("entrypoint", "main.py")
        module_name = f"my_persian_ai_plugin_{plugin_id}"
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise PluginError("بارگذاری افزونه ممکن نشد")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
            register = getattr(module, "register", None)
            if not callable(register):
                raise PluginError("فایل افزونه باید تابع register(api) داشته باشد")
            register(self.api)
            self.loaded[plugin_id] = module
            self.errors.pop(plugin_id, None)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            self.errors[plugin_id] = str(exc)
            raise PluginError(f"اجرای افزونه ناموفق بود: {exc}") from exc

    def _unload(self, plugin_id: str):
        module = self.loaded.pop(plugin_id, None)
        if module is not None:
            sys.modules.pop(module.__name__, None)
            # Rebuild API to remove registrations owned by unloaded plugins.
            self.api = PluginAPI()
            for folder in self.root.iterdir():
                if folder.is_dir() and folder.name != plugin_id and self._state.get(folder.name):
                    try:
                        self._load(folder)
                    except Exception:
                        continue

    def remove(self, plugin_id: str):
        self._unload(plugin_id)
        folder = self.root / plugin_id
        if not folder.is_dir() or folder.parent != self.root:
            raise PluginError("افزونه پیدا نشد")
        shutil.rmtree(folder)
        self._state.pop(plugin_id, None)
        self._write_state()

    def load_enabled(self):
        for plugin_id, enabled in list(self._state.items()):
            if enabled and (self.root / plugin_id).is_dir():
                try:
                    self._load(self.root / plugin_id)
                except Exception as exc:
                    self.errors[plugin_id] = str(exc)

    def run_tool(self, name: str, arguments: dict | None = None):
        item = self.api.tools.get(name)
        if not item:
            raise PluginError(f"ابزار افزونه‌ای «{name}» ثبت نشده است")
        return item["callback"](**(arguments or {}))
