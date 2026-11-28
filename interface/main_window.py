"""Main desktop window (PySide6): chat, history, status, training control, project files,
code suggestions, memory settings and export. Right-to-left, dark theme."""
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
            tr = Trainer(self.s.lm, self.s.dataset, self.s.ckpt, self.s.opt, self.s.settings, self.s.log)
            res = tr.run(self.steps, stop_event=self.stop_event,
                         on_step=lambda st, loss, lr: self.progress.emit(st, loss))
            self.finished_with.emit(res["reason"])
        except Exception as e:  # logged, never crashes the UI
            self.s.log.exception("training failed")
            self.finished_with.emit(f"خطا: {e}")


class MainWindow(QMainWindow):
    def __init__(self, system):
        super().__init__()
        self.s = system
        self.setWindowTitle("MY PERSIAN AI — Mj")
        self.resize(1280, 780)
        self.cid = self.s.convs.new_id()
        self.messages: list[dict] = []
        self.worker: TrainWorker | None = None
        self.project_root: Path | None = None
        self.suggestions: list[tuple] = []  # (rel_path, Issue)

        self.chat = ChatWidget()
        self.chat.message_sent.connect(self.on_message)
        self.setCentralWidget(self.chat)
        self._build_toolbar()
        self._build_docks()
        self.statusBar().showMessage("آماده")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_status)
        self.timer.start(2000)
        self.refresh_status()
        self.refresh_history()
        if self.s.settings.get("project_folder"):
            self.set_project(Path(self.s.settings["project_folder"]))

    # ---------- construction ----------
    def _build_toolbar(self):
        tb = QToolBar("ابزار")
        tb.setMovable(False)
        self.addToolBar(tb)
        self.btn_train = QPushButton("شروع آموزش")
        self.btn_train.setObjectName("primary")
        self.btn_train.clicked.connect(self.start_training)
        self.btn_stop = QPushButton("توقف آموزش")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_training)
        tb.addWidget(self.btn_train)
        tb.addWidget(self.btn_stop)
        for text, fn in (("انتخاب پوشهٔ پروژه", self.choose_project), ("یادگیری از حافظه", self.learn_memory),
                         ("حافظه", self.open_memory), ("برنامه‌نویس هوشمند", self.open_agent), ("خروجی گفتگو", self.export_chat),
                         ("گفتگوی جدید", self.new_chat), ("تنظیمات", self.open_settings)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            tb.addAction(a)

    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable)
        self.addDockWidget(area, d)
        return d

    def _build_docks(self):
        # history
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(self.load_conversation)
        self._dock("تاریخچهٔ گفتگوها", self.history, Qt.RightDockWidgetArea)
        # status
        box = QWidget()
        lay = QVBoxLayout(box)
        self.lbl_model, self.lbl_params, self.lbl_ram, self.lbl_net, self.lbl_train = (QLabel() for _ in range(5))
        self.ram_bar = QProgressBar()
        self.train_bar = QProgressBar()
        self.train_bar.setRange(0, TRAIN_STEPS)
        for w in (self.lbl_model, self.lbl_params, self.lbl_ram, self.ram_bar, self.lbl_net,
                  self.lbl_train, self.train_bar):
            lay.addWidget(w)
        lay.addStretch(1)
        self._dock("وضعیت", box, Qt.RightDockWidgetArea)
        # project files + suggestions
        self.fs = QFileSystemModel()
        self.tree = QTreeView()
        self.tree.setModel(self.fs)
        for c in (1, 2, 3):
            self.tree.hideColumn(c)
        self.tree.clicked.connect(self.on_file_clicked)
        self._dock("فایل‌های پروژه", self.tree, Qt.LeftDockWidgetArea)
        sbox = QWidget()
        sl = QVBoxLayout(sbox)
        self.sug_list = QListWidget()
        self.sug_list.itemDoubleClicked.connect(self.apply_suggestion)
        self.sug_info = QTextBrowser()
        self.sug_info.setMaximumHeight(110)
        hint = QLabel("دوبار کلیک روی پیشنهاد قابل‌اصلاح → نمایش تفاوت و درخواست تأیید")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        for w in (self.sug_list, self.sug_info, hint):
            sl.addWidget(w)
        self._dock("پیشنهادهای اصلاح کد", sbox, Qt.LeftDockWidgetArea)

    # ---------- status ----------
    def refresh_status(self):
        s = self.s
        trained = s.lm.trained_steps
        self.lbl_model.setText(
            f"مدل: {'حداقل گام آموزشی طی شده' if trained >= 100 else 'آموزش اولیه ناکافی'} ({trained} گام)"
        )
        self.lbl_params.setText(f"تعداد پارامترها: {s.lm.num_params:,}")
        free, mine = config.free_ram_mb(), config.process_ram_mb()
        self.lbl_ram.setText(f"RAM برنامه: {mine:.0f} MB | آزاد سیستم: {free:.0f} MB" if mine and free else "RAM: نامشخص")
        try:
            import psutil
            self.ram_bar.setValue(int(psutil.virtual_memory().percent))
        except Exception:
            pass
        if not s.settings.get("internet_enabled"):
            self.lbl_net.setText("اینترنت: غیرفعال (حالت محلی)")
        else:
            self.lbl_net.setText("اینترنت: " + ("متصل" if self._online() else "قطع"))

    @staticmethod
    def _online() -> bool:
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=1).close()
            return True
        except OSError:
            return False

    # ---------- chat ----------
    def on_message(self, text: str):
        self.chat.add_message("user", text)
        self.messages.append({"role": "user", "text": text})
        try:
            r = self.s.engine.reply(text)
        except Exception as e:
            self.s.log.exception("reply failed")
            r = {"text": f"خطا: {e}"}
        self.chat.add_message("model", r["text"])
        self.messages.append({"role": "model", "text": r["text"]})
        if self.s.convs.save(self.cid, self.messages):
            self.refresh_history()

    def refresh_history(self):
        self.history.clear()
        for cid, title in self.s.convs.list():
            self.history.addItem(f"{title}  [{cid}]")

    def load_conversation(self, item):
        cid = item.text().rsplit("[", 1)[1].rstrip("]")
        self.cid, self.messages = cid, self.s.convs.load(cid)
        self.chat.clear()
        for m in self.messages:
            self.chat.add_message(m["role"], m["text"])

    def new_chat(self):
        self.cid, self.messages = self.s.convs.new_id(), []
        self.s.memory.clear_short()
        self.chat.clear()

    def export_chat(self):
        if not self.messages:
            return
        path, flt = QFileDialog.getSaveFileName(self, "خروجی گفتگو", "chat.txt", "Text (*.txt);;JSON (*.json)")
        if path:
            self.s.convs.export(self.messages, Path(path), "json" if path.endswith(".json") else "txt")
            self.statusBar().showMessage(f"ذخیره شد: {path}", 5000)

    # ---------- training ----------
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
            QMessageBox.information(self, "یادگیری از حافظه",
                                    "هیچ موردی برای آموزش تأیید نشده است (از پنجرهٔ «حافظه» تأیید کنید).")
            return
        if QMessageBox.question(self, "یادگیری از حافظه",
                                f"مدل با {len(samples)} نمونهٔ تأییدشده آموزش مجدد می‌بیند. "
                                "از وزن‌های قبلی نسخهٔ پشتیبان گرفته می‌شود و در صورت افت کیفیت برگردانده می‌شوند. ادامه؟") != QMessageBox.Yes:
            return
        self.btn_train.setEnabled(False)
        try:
            rep = learn_from_memory(
                self.s.lm, self.s.dataset, samples, self.s.ckpt, self.s.settings,
                logger=self.s.log, optimizer=self.s.opt
            )
        finally:
            self.btn_train.setEnabled(True)
        QMessageBox.information(self, "نتیجه", f"{rep['reason']}\nقبل: {rep.get('before')}\nبعد: {rep.get('after')}")
        self.refresh_status()

    def open_agent(self):
        if not self.project_root or not self.project_root.exists():
            QMessageBox.information(self, "برنامه‌نویس هوشمند", "ابتدا پوشه پروژه را انتخاب کنید.")
            self.choose_project()
        if not self.project_root or not self.project_root.exists():
            return
        dialog = PythonAgentDialog(self.project_root, self.s.settings, config.PATHS["backups"], self)
        dialog.exec()
        self.set_project(self.project_root)

    # ---------- memory / settings ----------
    def open_memory(self):
        MemoryDialog(self.s.memory, self).exec()

    def open_settings(self):
        if SettingsDialog(self.s.settings, self).exec():
            config.save_settings(self.s.settings)
            self.refresh_status()

    # ---------- project / code ----------
    def choose_project(self):
        d = QFileDialog.getExistingDirectory(self, "انتخاب پوشهٔ پروژه")
        if d:
            self.set_project(Path(d))
            self.s.settings["project_folder"] = d
            config.save_settings(self.s.settings)

    def set_project(self, root: Path):
        self.project_root = root
        self.editor = CodeEditor(root, config.PATHS["backups"])
        self.fs.setRootPath(str(root))
        self.tree.setRootIndex(self.fs.index(str(root)))
        rep = analyze_project(root)
        py = rep["python"]
        self.sug_info.setHtml(
            f"<div dir='rtl'>فایل پایتون: {py['files']} | خط: {py['lines']} | تابع: {py['functions']} | "
            f"کلاس: {py['classes']} | مشکل: {py['issues']} (خطا: {py['errors']})</div>")
        self.suggestions = [(rel, i) for rel, i in rep["problems"]]
        self.sug_list.clear()
        for rel, i in self.suggestions:
            mark = "🔧 " if i.fix else ""
            self.sug_list.addItem(f"{mark}{rel}:{i.line} — {i.message}")

    def on_file_clicked(self, index: QModelIndex):
        p = Path(self.fs.filePath(index))
        if p.suffix.lower() != ".py" or not self.project_root:
            return
        issues = analyze_source(p.read_text(encoding="utf-8", errors="replace"), str(p))
        rel = str(p.relative_to(self.project_root))
        self.suggestions = [(rel, i) for i in issues]
        self.sug_list.clear()
        for _, i in self.suggestions:
            self.sug_list.addItem(f"{'🔧 ' if i.fix else ''}{rel}:{i.line} — {i.message}")
        if not issues:
            self.sug_list.addItem("مشکلی پیدا نشد ✔")

    def apply_suggestion(self, item):
        row = self.sug_list.row(item)
        if row >= len(self.suggestions):
            return
        rel, issue = self.suggestions[row]
        if not issue.fix:
            QMessageBox.information(self, "پیشنهاد", issue.message + "\n(اصلاح خودکار ندارد؛ دستی اصلاح کنید.)")
            return
        prop = self.editor.propose_line_fix(Path(rel), issue.fix)
        box = QMessageBox(self)
        box.setWindowTitle("تأیید تغییر")
        box.setText("این تغییر اعمال شود؟ (قبل از تغییر نسخهٔ پشتیبان گرفته می‌شود)")
        box.setDetailedText(prop.diff)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        if box.exec() == QMessageBox.Yes:
            bak = self.editor.apply(prop, approved=True)
            self.statusBar().showMessage(f"اعمال شد؛ پشتیبان: {bak}", 8000)
            self.set_project(self.project_root)

    def closeEvent(self, ev):
        if self.worker and self.worker.isRunning():
            self.worker.stop_event.set()
            self.worker.wait(5000)
        super().closeEvent(ev)


def run_gui(system):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setLayoutDirection(Qt.RightToLeft)
    app.setStyleSheet(DARK_QSS)
    w = MainWindow(system)
    w.show()
    sys.exit(app.exec())
