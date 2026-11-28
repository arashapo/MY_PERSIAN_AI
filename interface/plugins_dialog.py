"""Plugin manager dialog."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QTextBrowser, QVBoxLayout,
)


class PluginsDialog(QDialog):
    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.setWindowTitle("مدیریت افزونه‌ها")
        self.resize(720, 480)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("افزونه‌های نصب‌شده"))
        self.items = QListWidget()
        self.items.currentItemChanged.connect(self._show_details)
        layout.addWidget(self.items, 1)
        self.details = QTextBrowser()
        self.details.setMaximumHeight(105)
        layout.addWidget(self.details)
        row = QHBoxLayout()
        self.install_btn = QPushButton("نصب افزونه ZIP")
        self.toggle_btn = QPushButton("فعال‌سازی / غیرفعال‌سازی")
        self.remove_btn = QPushButton("حذف افزونه")
        close_btn = QPushButton("بستن")
        for button in (self.install_btn, self.toggle_btn, self.remove_btn, close_btn):
            row.addWidget(button)
        layout.addLayout(row)
        self.install_btn.clicked.connect(self.install)
        self.toggle_btn.clicked.connect(self.toggle)
        self.remove_btn.clicked.connect(self.remove)
        close_btn.clicked.connect(self.accept)
        self.refresh()

    def refresh(self):
        self.items.clear()
        for plugin in self.manager.list_plugins():
            state = "فعال" if plugin["enabled"] else "غیرفعال"
            item = QListWidgetItem(f'{plugin["name"]}  ·  v{plugin["version"]}  ·  {state}')
            item.setData(256, plugin)
            self.items.addItem(item)

    def _selected(self):
        item = self.items.currentItem()
        return item.data(256) if item else None

    def _show_details(self, current, _previous=None):
        plugin = current.data(256) if current else None
        if not plugin:
            self.details.clear()
            return
        self.details.setPlainText(
            f'شناسه: {plugin["id"]}\n{plugin["description"]}\n'
            + (f'خطا: {plugin["error"]}' if plugin["error"] else "")
        )

    def install(self):
        path, _ = QFileDialog.getOpenFileName(self, "انتخاب بسته افزونه", "", "Plugin ZIP (*.zip)")
        if not path:
            return
        try:
            plugin_id = self.manager.install_zip(path)
            self.refresh()
            QMessageBox.information(self, "نصب شد", f"افزونه {plugin_id} نصب شد. برای اجرا آن را فعال کنید.")
        except Exception as exc:
            QMessageBox.critical(self, "خطای نصب", str(exc))

    def toggle(self):
        plugin = self._selected()
        if not plugin:
            return
        enabled = not plugin["enabled"]
        if enabled:
            answer = QMessageBox.warning(
                self, "هشدار امنیتی",
                "افزونه می‌تواند با دسترسی برنامه اجرا شود و به فایل‌ها و شبکه دسترسی داشته باشد. "
                "فقط افزونه‌ای را فعال کنید که منبع آن را می‌شناسید. ادامه می‌دهید؟",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        try:
            self.manager.set_enabled(plugin["id"], enabled)
            self.refresh()
        except Exception as exc:
            QMessageBox.critical(self, "خطای افزونه", str(exc))
            self.refresh()

    def remove(self):
        plugin = self._selected()
        if not plugin:
            return
        answer = QMessageBox.question(
            self, "حذف افزونه", f'افزونه «{plugin["name"]}» حذف شود؟',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            try:
                self.manager.remove(plugin["id"])
                self.refresh()
            except Exception as exc:
                QMessageBox.critical(self, "خطا", str(exc))
