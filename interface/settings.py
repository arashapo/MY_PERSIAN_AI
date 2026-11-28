"""Settings dialog (privacy switches) and memory manager dialog (view / edit / delete)."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QInputDialog, QLabel, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QLineEdit)


class SettingsDialog(QDialog):
    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("تنظیمات و حریم خصوصی")
        self.s = settings
        lay = QVBoxLayout(self)
        self.net = QCheckBox("اجازهٔ جست‌وجوی اینترنتی (پیش‌فرض: خاموش)")
        self.mem = QCheckBox("اجازهٔ ذخیرهٔ حافظهٔ بلندمدت")
        self.conv = QCheckBox("ذخیرهٔ تاریخچهٔ گفتگوها روی دیسک")
        self.net.setChecked(settings.get("internet_enabled", False))
        self.mem.setChecked(settings.get("long_term_memory_enabled", False))
        self.conv.setChecked(settings.get("save_conversations", False))
        self.ollama_url = QLineEdit(settings.get("ollama_url", "http://127.0.0.1:11434"))
        self.ollama_model = QLineEdit(settings.get("ollama_model", "qwen2.5-coder:3b"))
        lay.addWidget(QLabel("آدرس Ollama محلی:"))
        lay.addWidget(self.ollama_url)
        lay.addWidget(QLabel("نام مدل محلی (مثلاً qwen2.5-coder:3b):"))
        lay.addWidget(self.ollama_model)
        for w in (self.net, self.mem, self.conv):
            lay.addWidget(w)
        note = QLabel("هیچ فایل یا داده‌ای بدون اجازهٔ شما ارسال یا حذف نمی‌شود. "
                      "اطلاعات حساس هرگز وارد آموزش نمی‌شوند.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QHBoxLayout()
        ok, cancel = QPushButton("ذخیره"), QPushButton("انصراف")
        ok.setObjectName("primary")
        ok.clicked.connect(self._save)
        cancel.clicked.connect(self.reject)
        row.addWidget(ok)
        row.addWidget(cancel)
        lay.addLayout(row)

    def _save(self):
        self.s["internet_enabled"] = self.net.isChecked()
        self.s["long_term_memory_enabled"] = self.mem.isChecked()
        self.s["save_conversations"] = self.conv.isChecked()
        self.s["ollama_url"] = self.ollama_url.text().strip() or "http://127.0.0.1:11434"
        self.s["ollama_model"] = self.ollama_model.text().strip() or "qwen2.5-coder:3b"
        self.accept()


class MemoryDialog(QDialog):
    def __init__(self, memory, parent=None):
        super().__init__(parent)
        self.setWindowTitle("حافظهٔ بلندمدت")
        self.resize(640, 420)
        self.mem = memory
        lay = QVBoxLayout(self)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "متن", "حساس", "مجاز برای آموزش"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        for text, fn in (("ویرایش", self._edit), ("حذف", self._delete), ("تغییر مجوز آموزش", self._toggle)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self._load()

    def _load(self):
        rows = self.mem.list_all()
        self.table.setRowCount(len(rows))
        for r, (mid, text, _tags, sens, train) in enumerate(rows):
            for c, v in enumerate((mid, text, "بله" if sens else "خیر", "بله" if train else "خیر")):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))

    def _sel(self):
        r = self.table.currentRow()
        if r < 0:
            return None
        return int(self.table.item(r, 0).text()), self.table.item(r, 1).text(), self.table.item(r, 3).text() == "بله"

    def _edit(self):
        s = self._sel()
        if s:
            t, ok = QInputDialog.getText(self, "ویرایش", "متن جدید:", text=s[1])
            if ok and t.strip():
                self.mem.update(s[0], t)
                self._load()

    def _delete(self):
        s = self._sel()
        if s and QMessageBox.question(self, "حذف", "این مورد برای همیشه حذف شود؟") == QMessageBox.Yes:
            self.mem.delete(s[0])
            self._load()

    def _toggle(self):
        s = self._sel()
        if s:
            ok, msg = self.mem.set_training_approval(s[0], not s[2])
            if not ok:
                QMessageBox.warning(self, "مجاز نیست", msg)
            self._load()
