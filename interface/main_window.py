"""Main desktop window (PySide6): Fluent workspace shell, chat, project tools and training."""
from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QModelIndex, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QFileSystemModel, QLabel,
                               QListWidget, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QTextBrowser, QToolBar, QTreeView, QVBoxLayout, QWidget)

import config
from coding.code_editor import CodeEditor
from coding.error_detector import analyze_source
from coding.project_analyzer import analyze_project
from interface.chat_widget import ChatWidget
from interface.agent_dialog import PythonAgentDialog
from interface.settings import MemoryDialog, SettingsDialog
from interface.plugins_dialog import PluginsDialog
from interface.styles import DARK_QSS
from learning.trainer import Trainer, learn_from_memory

TRAIN_STEPS = 300


class TrainWorker(QThread):
    progress = Signal(int, float)
    finished_with = Signal(str)

    def __init__(self, system, steps):
        super().__init__()
        self.s, self.steps = system, steps
        self.stop_event = threading.Event()

    def run(self):
        try:
            trainer = Trainer(self.s.lm, self.s.dataset, self.s.ckpt, self.s.opt,
                              self.s.settings, self.s.log)
            result = trainer.run(
                self.steps, stop_event=self.stop_event,
                on_step=lambda step, loss, lr: self.progress.emit(step, loss)
            )
            self.finished_with.emit(result["reason"])
        except Exception as exc:
            self.s.log.exception("training failed")
            self.finished_with.emit(f"خطا: {exc}")


class ChatWorker(QThread):
    completed = Signal(object)
    def __init__(self, engine, prompt):
        super().__init__()
        self.engine, self.prompt = engine, prompt
    def run(self):
        try:
            self.completed.emit(self.engine.reply(self.prompt))
        except Exception as exc:
            self.completed.emit({"text": f"خطا در پاسخ‌گویی: {exc}", "source": "error"})


class OllamaCheckWorker(QThread):
    checked = Signal(bool, str)
    def __init__(self, engine):
        super().__init__()
        self.engine = engine
    def run(self):
        try:
            ok, message = self.engine.check_ollama()
        except Exception as exc:
            ok, message = False, f"خطا در بررسی اتصال: {exc}"
        self.checked.emit(ok, message)


class MainWindow(QMainWindow):
    def __init__(self, system):
        super().__init__()
        self.s = system
        self.setWindowTitle("MY PERSIAN AI — Fluent Workspace")
        self.resize(1440, 900)
        self.setMinimumSize(1050, 680)
        self.cid = self.s.convs.new_id()
        self.messages: list[dict] = []
        self.worker: TrainWorker | None = None
        self.chat_worker = None
        self.ollama_worker = None
        self._ollama_connected = False
        self.project_root: Path | None = None
        self.suggestions: list[tuple] = []

        self.chat = ChatWidget()
        self.chat.message_sent.connect(self.on_message)
        self.setCentralWidget(self.chat)
        self._build_toolbar()
        self._build_docks()
        self._build_statusbar()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_status)
        self.timer.start(2500)
        self.refresh_status()
        self.check_ollama_connection()
        self.refresh_history()
        if self.s.settings.get("project_folder"):
            self.set_project(Path(self.s.settings["project_folder"]))

    def _build_toolbar(self):
        toolbar = QToolBar("Workspace")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        brand = QLabel("✳  MY PERSIAN AI")
        brand.setObjectName("brand")
        toolbar.addWidget(brand)
        divider = QLabel("  /  ")
        divider.setObjectName("muted")
        toolbar.addWidget(divider)
        self.project_label = QLabel("پوشه‌ای انتخاب نشده")
        self.project_label.setObjectName("muted")
        toolbar.addWidget(self.project_label)
        toolbar.addSeparator()

        self.btn_ollama = QPushButton("اتصال Ollama")
        self.btn_ollama.setObjectName("ghost")
        self.btn_ollama.clicked.connect(self.check_ollama_connection)
        toolbar.addWidget(self.btn_ollama)

        choose = QPushButton("▣  انتخاب پوشه")
        choose.setObjectName("ghost")
        choose.clicked.connect(self.choose_project)
        toolbar.addWidget(choose)

        toolbar.addSeparator()
        self.btn_train = QPushButton("▶  آموزش")
        self.btn_train.setObjectName("primary")
        self.btn_train.clicked.connect(self.start_training)
        self.btn_stop = QPushButton("■  توقف")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_training)
        toolbar.addWidget(self.btn_train)
        toolbar.addWidget(self.btn_stop)

        for title, callback in (
            ("افزونه‌ها", self.open_plugins),
            ("برنامه‌نویس هوشمند", self.open_agent),
            ("حافظه", self.open_memory),
            ("تنظیمات", self.open_settings),
        ):
            action = QAction(title, self)
            action.triggered.connect(callback)
            toolbar.addAction(action)

    def _dock(self, title, widget, area, width=250):
        dock = QDockWidget(title, self)
        dock.setObjectName("dock_" + title.replace(" ", "_"))
        dock.setWidget(widget)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, dock)
        dock.setMinimumWidth(width - 35)
        dock.setMaximumWidth(width + 100)
        self.resizeDocks([dock], [width], Qt.Horizontal)
        return dock

    def _build_docks(self):
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(self.load_conversation)
        self._dock("گفتگوهای اخیر", self.history, Qt.RightDockWidgetArea, 245)

        status_box = QWidget()
        status_layout = QVBoxLayout(status_box)
        status_layout.setContentsMargins(14, 14, 14, 14)
        status_layout.setSpacing(10)
        self.lbl_model, self.lbl_params, self.lbl_ram, self.lbl_net, self.lbl_train = (
            QLabel() for _ in range(5)
        )
        self.lbl_model.setWordWrap(True)
        self.lbl_ram.setWordWrap(True)
        self.ram_bar = QProgressBar()
        self.train_bar = QProgressBar()
        self.train_bar.setRange(0, TRAIN_STEPS)
        for label in (self.lbl_model, self.lbl_params, self.lbl_ram):
            label.setObjectName("muted")
        for widget in (self.lbl_model, self.lbl_params, self.lbl_ram, self.ram_bar,
                       self.lbl_net, self.lbl_train, self.train_bar):
            status_layout.addWidget(widget)
        status_layout.addStretch(1)
        self._dock("وضعیت هوش مصنوعی", status_box, Qt.RightDockWidgetArea, 245)

        self.fs = QFileSystemModel()
        self.tree = QTreeView()
        self.tree.setModel(self.fs)
        for column in (1, 2, 3):
            self.tree.hideColumn(column)
        self.tree.clicked.connect(self.on_file_clicked)
        self._dock("فایل‌های پروژه", self.tree, Qt.LeftDockWidgetArea, 255)

        suggestions_box = QWidget()
        suggestions_layout = QVBoxLayout(suggestions_box)
        suggestions_layout.setContentsMargins(10, 10, 10, 10)
        self.sug_list = QListWidget()
        self.sug_list.itemDoubleClicked.connect(self.apply_suggestion)
        self.sug_info = QTextBrowser()
        self.sug_info.setMaximumHeight(115)
        hint = QLabel("برای مشاهده و تأیید اصلاح، روی پیشنهاد دوبار کلیک کنید.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        for widget in (self.sug_list, self.sug_info, hint):
            suggestions_layout.addWidget(widget)
        self._dock("بررسی و اصلاح کد", suggestions_box, Qt.LeftDockWidgetArea, 255)

    def _build_statusbar(self):
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        self.status_model = QLabel("●  Ollama: در حال بررسی")
        self.status_model.setStyleSheet("color:#78c99a;padding:0 9px;")
        self.status_cpu = QLabel("CPU: —")
        self.status_ram = QLabel("RAM: —")
        self.status_encoding = QLabel("UTF-8")
        for widget in (self.status_model, self.status_cpu, self.status_ram, self.status_encoding):
            bar.addPermanentWidget(widget)

    def refresh_status(self):
        system = self.s
        trained = system.lm.trained_steps
        self.lbl_model.setText(
            f"مدل: {'آموزش پایه تکمیل شده' if trained >= 100 else 'در حال آماده‌سازی'} ({trained} گام)"
        )
        self.lbl_params.setText(f"پارامترها: {system.lm.num_params:,}")
        free, mine = config.free_ram_mb(), config.process_ram_mb()
        self.lbl_ram.setText(
            f"حافظه برنامه: {mine:.0f} MB\nحافظه آزاد سیستم: {free:.0f} MB"
            if mine and free else "RAM: نامشخص"
        )
        try:
            import psutil
            vm = psutil.virtual_memory()
            cpu = psutil.cpu_percent(interval=None)
            self.ram_bar.setValue(int(vm.percent))
            self.status_cpu.setText(f"CPU: {cpu:.0f}%")
            self.status_ram.setText(f"RAM: {vm.percent:.0f}%")
        except Exception:
            self.status_cpu.setText("CPU: نامشخص")
            self.status_ram.setText("RAM: نامشخص")
        if not system.settings.get("internet_enabled"):
            self.lbl_net.setText("اینترنت: غیرفعال")
        else:
            self.lbl_net.setText("اینترنت: " + ("متصل" if self._online() else "قطع"))
        self.status_model.setText("●  Ollama متصل" if self._ollama_connected else "●  Ollama قطع · حالت پشتیبان")
        self.status_model.setStyleSheet("color:#78c99a;padding:0 9px;" if self._ollama_connected else "color:#e0a05a;padding:0 9px;")
        if self.project_root:
            self.project_label.setText(self.project_root.name)

    @staticmethod
    def _online() -> bool:
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=1).close()
            return True
        except OSError:
            return False

    def on_message(self, text: str):
        if self.chat_worker and self.chat_worker.isRunning():
            return
        self.chat.add_message("user", text)
        self.messages.append({"role": "user", "text": text})
        self.chat.send_btn.setEnabled(False)
        self.chat.input.setEnabled(False)
        self.chat.mode_label.setText("●  در حال دریافت پاسخ…")
        self.chat_worker = ChatWorker(self.s.engine, text)
        self.chat_worker.completed.connect(self.on_chat_completed)
        self.chat_worker.start()

    def on_chat_completed(self, result):
        answer = str(result.get("text", "پاسخی دریافت نشد"))
        self.chat.add_message("model", answer)
        self.messages.append({"role": "model", "text": answer})
        self.chat.send_btn.setEnabled(True)
        self.chat.input.setEnabled(True)
        if self.s.convs.save(self.cid, self.messages):
            self.refresh_history()
        if result.get("source") == "ollama":
            self._ollama_connected = True
        elif result.get("fallback_reason"):
            self._ollama_connected = False
        self.status_model.setText("●  Ollama متصل" if self._ollama_connected else "●  Ollama قطع · حالت پشتیبان")
        self.status_model.setStyleSheet(
            "color:#78c99a;padding:0 9px;" if self._ollama_connected else "color:#e0a05a;padding:0 9px;")
        self.chat.mode_label.setText(
            "●  پاسخ‌گویی با Ollama" if self._ollama_connected else "●  هوش داخلی / پشتیبان")
        fallback_reason = result.get("fallback_reason")
        if result.get("source") == "ollama":
            self.statusBar().showMessage("پاسخ از Ollama دریافت شد.", 8000)
        elif fallback_reason:
            # Keep the full Ollama error visible and make it easy to copy.
            self.statusBar().showMessage(
                f"خطای Ollama؛ پاسخ از حالت پشتیبان: {fallback_reason}", 20000
            )
            self.show_ollama_error(
                "خطای Ollama",
                f"پاسخ از حالت پشتیبان دریافت شد.\n\nجزئیات خطا:\n{fallback_reason}"
            )
        else:
            self.statusBar().showMessage("پاسخ از حالت پشتیبان داخلی دریافت شد.", 8000)

    def check_ollama_connection(self):
        if self.ollama_worker and self.ollama_worker.isRunning():
            return
        self.btn_ollama.setEnabled(False)
        self.btn_ollama.setText("در حال بررسی…")
        self.ollama_worker = OllamaCheckWorker(self.s.engine)
        self.ollama_worker.checked.connect(self.on_ollama_checked)
        self.ollama_worker.start()

    def on_ollama_checked(self, connected, message):
        self._ollama_connected = bool(connected)
        self.btn_ollama.setEnabled(True)
        self.btn_ollama.setText("Ollama متصل است" if connected else "اتصال Ollama")
        self.status_model.setText("●  Ollama متصل" if connected else "●  Ollama قطع · حالت پشتیبان")
        self.status_model.setStyleSheet(
            "color:#78c99a;padding:0 9px;" if connected else "color:#e0a05a;padding:0 9px;")
        self.chat.mode_label.setText(
            "●  پاسخ‌گویی با Ollama" if connected else "●  هوش داخلی / پشتیبان")
        if connected:
            self.statusBar().showMessage(message, 10000)
        else:
            self.show_ollama_error("اتصال به Ollama برقرار نشد", message)

    def show_ollama_error(self, title, message):
        """Show an Ollama error with a one-click copy action."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(title)
        box.setText(message)
        copy_button = box.addButton("کپی خطا", QMessageBox.ActionRole)
        box.addButton("بستن", QMessageBox.AcceptRole)
        box.exec()
        if box.clickedButton() == copy_button:
            QApplication.clipboard().setText(str(message))
            self.statusBar().showMessage("متن خطای Ollama کپی شد.", 5000)

    def refresh_history(self):
        self.history.clear()
        for cid, title in self.s.convs.list():
            self.history.addItem(f"{title}  [{cid}]")

    def load_conversation(self, item):
        cid = item.text().rsplit("[", 1)[1].rstrip("]")
        self.cid, self.messages = cid, self.s.convs.load(cid)
        self.chat.clear()
        for message in self.messages:
            self.chat.add_message(message["role"], message["text"])

    def new_chat(self):
        self.cid, self.messages = self.s.convs.new_id(), []
        self.s.memory.clear_short()
        self.chat.clear()

    def export_chat(self):
        if not self.messages:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "خروجی گفتگو", "chat.txt", "Text (*.txt);;JSON (*.json)"
        )
        if path:
            self.s.convs.export(self.messages, Path(path), "json" if path.endswith(".json") else "txt")
            self.statusBar().showMessage(f"ذخیره شد: {path}", 5000)

    def start_training(self):
        if self.worker and self.worker.isRunning():
            return
        self.train_bar.setValue(0)
        self.train_start = self.s.lm.trained_steps
        self.worker = TrainWorker(self.s, TRAIN_STEPS)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_with.connect(self.on_train_done)
        self.btn_train.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.worker.start()

    def stop_training(self):
        if self.worker:
            self.worker.stop_event.set()

    def on_progress(self, step, loss):
        self.lbl_train.setText(f"آموزش: گام {step} | loss {loss:.3f}")
        self.train_bar.setValue(min(TRAIN_STEPS, step - self.train_start))

    def on_train_done(self, reason):
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_train.setText(f"آموزش پایان یافت: {reason}")
        self.refresh_status()

    def learn_memory(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "یادگیری از حافظه", "ابتدا آموزش فعلی را متوقف یا تمام کنید.")
            return
        samples = self.s.memory.training_samples()
        if not samples:
            QMessageBox.information(
                self, "یادگیری از حافظه",
                "هیچ موردی برای آموزش تأیید نشده است (از پنجرهٔ حافظه تأیید کنید)."
            )
            return
        answer = QMessageBox.question(
            self, "یادگیری از حافظه",
            f"مدل با {len(samples)} نمونهٔ تأییدشده آموزش مجدد می‌بیند. ادامه؟"
        )
        if answer != QMessageBox.Yes:
            return
        self.btn_train.setEnabled(False)
        try:
            report = learn_from_memory(
                self.s.lm, self.s.dataset, samples, self.s.ckpt, self.s.settings,
                logger=self.s.log, optimizer=self.s.opt
            )
        finally:
            self.btn_train.setEnabled(True)
        QMessageBox.information(
            self, "نتیجه",
            f"{report['reason']}\nقبل: {report.get('before')}\nبعد: {report.get('after')}"
        )
        self.refresh_status()

    def open_plugins(self):
        """Open the plugin manager dialog."""
        manager = getattr(self.s, "plugins", None)
        if manager is None:
            QMessageBox.warning(self, "مدیریت افزونه‌ها", "مدیر افزونه‌ها در سیستم بارگذاری نشده است.")
            return
        PluginsDialog(manager, self).exec()

    def open_agent(self):
        if not self.project_root or not self.project_root.exists():
            QMessageBox.information(self, "برنامه‌نویس هوشمند", "ابتدا پوشه پروژه را انتخاب کنید.")
            self.choose_project()
        if not self.project_root or not self.project_root.exists():
            return
        dialog = PythonAgentDialog(
            self.project_root, self.s.settings, config.PATHS["backups"], self
        )
        dialog.exec()
        self.set_project(self.project_root)

    def open_memory(self):
        MemoryDialog(self.s.memory, self).exec()

    def open_settings(self):
        if SettingsDialog(self.s.settings, self).exec():
            config.save_settings(self.s.settings)
            self.refresh_status()

    def choose_project(self):
        directory = QFileDialog.getExistingDirectory(self, "انتخاب پوشهٔ پروژه")
        if directory:
            self.set_project(Path(directory))
            self.s.settings["project_folder"] = directory
            config.save_settings(self.s.settings)

    def set_project(self, root: Path):
        self.project_root = root
        self.editor = CodeEditor(root, config.PATHS["backups"])
        self.fs.setRootPath(str(root))
        self.tree.setRootIndex(self.fs.index(str(root)))
        report = analyze_project(root)
        python = report["python"]
        self.sug_info.setHtml(
            f"<div dir='rtl'>فایل پایتون: {python['files']} | خط: {python['lines']} | "
            f"تابع: {python['functions']} | کلاس: {python['classes']} | "
            f"مشکل: {python['issues']} (خطا: {python['errors']})</div>"
        )
        self.suggestions = [(relative, issue) for relative, issue in report["problems"]]
        self.sug_list.clear()
        for relative, issue in self.suggestions:
            marker = "🔧 " if issue.fix else ""
            self.sug_list.addItem(f"{marker}{relative}:{issue.line} — {issue.message}")

    def on_file_clicked(self, index: QModelIndex):
        path = Path(self.fs.filePath(index))
        if path.suffix.lower() != ".py" or not self.project_root:
            return
        issues = analyze_source(path.read_text(encoding="utf-8", errors="replace"), str(path))
        relative = str(path.relative_to(self.project_root))
        self.suggestions = [(relative, issue) for issue in issues]
        self.sug_list.clear()
        for _, issue in self.suggestions:
            marker = "🔧 " if issue.fix else ""
            self.sug_list.addItem(f"{marker}{relative}:{issue.line} — {issue.message}")
        if not issues:
            self.sug_list.addItem("مشکلی پیدا نشد ✔")

    def apply_suggestion(self, item):
        row = self.sug_list.row(item)
        if row >= len(self.suggestions):
            return
        relative, issue = self.suggestions[row]
        if not issue.fix:
            QMessageBox.information(self, "پیشنهاد", issue.message + "\n(اصلاح خودکار ندارد؛ دستی اصلاح کنید.)")
            return
        proposal = self.editor.propose_line_fix(Path(relative), issue.fix)
        box = QMessageBox(self)
        box.setWindowTitle("تأیید تغییر")
        box.setText("این تغییر اعمال شود؟ (قبل از تغییر نسخهٔ پشتیبان گرفته می‌شود)")
        box.setDetailedText(proposal.diff)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        if box.exec() == QMessageBox.Yes:
            backup = self.editor.apply(proposal, approved=True)
            self.statusBar().showMessage(f"اعمال شد؛ پشتیبان: {backup}", 8000)
            self.set_project(self.project_root)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.stop_event.set()
            self.worker.wait(5000)
        if self.chat_worker and self.chat_worker.isRunning():
            self.chat_worker.wait(1000)
        if self.ollama_worker and self.ollama_worker.isRunning():
            self.ollama_worker.wait(1000)
        super().closeEvent(event)


def run_gui(system):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setLayoutDirection(Qt.RightToLeft)
    app.setStyleSheet(DARK_QSS)
    window = MainWindow(system)
    window.show()
    sys.exit(app.exec())
