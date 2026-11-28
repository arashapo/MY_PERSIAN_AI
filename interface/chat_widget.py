"""Chat view + input box (RTL)."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton, QTextBrowser, QVBoxLayout, QWidget


class ChatWidget(QWidget):
    message_sent = Signal(str)

    def __init__(self):
        super().__init__()
        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("پیام خود را بنویسید… (Enter ارسال، Shift+Enter خط جدید)")
        self.input.setFixedHeight(70)
        self.input.installEventFilter(self)
        self.send_btn = QPushButton("ارسال")
        self.send_btn.setObjectName("primary")
        self.send_btn.clicked.connect(self._send)
        row = QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn)
        lay = QVBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addLayout(row)

    def eventFilter(self, obj, ev):
        if obj is self.input and ev.type() == ev.Type.KeyPress:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not (ev.modifiers() & Qt.ShiftModifier):
                self._send()
                return True
        return super().eventFilter(obj, ev)

    def _send(self):
        t = self.input.toPlainText().strip()
        if t:
            self.input.clear()
            self.message_sent.emit(t)

    def add_message(self, role: str, text: str):
        color = "#2b4a7a" if role == "user" else "#2d313c"
        who = "شما" if role == "user" else "مدل"
        body = html.escape(text).replace("\n", "<br>")
        self.view.append(
            f"<div dir='rtl' style='background:{color}; border-radius:10px; padding:8px; margin:4px;'>"
            f"<b>{who}:</b> {body}</div>"
        )

    def clear(self):
        self.view.clear()
