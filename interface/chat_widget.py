"""Fluent-inspired Persian chat workspace."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QTextBrowser, QVBoxLayout, QWidget
)


class ChatWidget(QWidget):
    message_sent = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("chatWorkspace")
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 20, 28, 18)
        root.setSpacing(14)

        self.heading = QLabel("گفتگو با هوش مصنوعی")
        self.heading.setObjectName("brand")
        self.subtitle = QLabel("فضای کاری هوشمند شما برای تحلیل، یادگیری و توسعهٔ پایتون")
        self.subtitle.setObjectName("muted")
        root.addWidget(self.heading)
        root.addWidget(self.subtitle)

        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.view.setFrameShape(QFrame.NoFrame)
        self.view.setStyleSheet(
            "QTextBrowser { background: transparent; border: none; padding: 12px 8px; }"
        )
        self.view.document().setDefaultStyleSheet(
            "body { color:#e1e2e9; font-family:'Vazirmatn','Segoe UI'; font-size:10pt; }"
        )
        root.addWidget(self.view, 1)
        self._show_welcome()

        composer = QFrame()
        composer.setObjectName("composerCard")
        composer.setStyleSheet(
            "QFrame#composerCard { background:#191c21; border:1px solid rgba(255,255,255,0.10); border-radius:16px; }"
        )
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(13, 10, 13, 10)
        composer_layout.setSpacing(8)

        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("پیامت را بنویس… دربارهٔ کد، پروژه یا هر موضوعی سؤال کن")
        self.input.setFixedHeight(76)
        self.input.setFrameShape(QFrame.NoFrame)
        self.input.setStyleSheet(
            "QPlainTextEdit { background:transparent; border:none; padding:7px; }"
        )
        self.input.installEventFilter(self)
        composer_layout.addWidget(self.input)

        actions = QHBoxLayout()
        self.attach_btn = QPushButton("＋  پیوست")
        self.attach_btn.setObjectName("ghost")
        self.mode_label = QLabel("●  مدل محلی")
        self.mode_label.setObjectName("muted")
        self.send_btn = QPushButton("ارسال  ↑")
        self.send_btn.setObjectName("primary")
        self.send_btn.clicked.connect(self._send)
        actions.addWidget(self.attach_btn)
        actions.addStretch(1)
        actions.addWidget(self.mode_label)
        actions.addWidget(self.send_btn)
        composer_layout.addLayout(actions)
        root.addWidget(composer)

        hint = QLabel("Enter برای ارسال  ·  Shift + Enter برای خط جدید")
        hint.setObjectName("muted")
        hint.setAlignment(Qt.AlignHCenter)
        root.addWidget(hint)

    def _show_welcome(self):
        self.view.setHtml(
            "<div dir='rtl' style='text-align:center; margin-top:70px;'>"
            "<div style='font-size:38px;color:#d97757;'>✳</div>"
            "<div style='font-size:25px;font-weight:600;color:#f0e9e6;margin:12px;'>"
            "از کجا شروع کنیم؟</div>"
            "<div style='font-size:13px;color:#a39a98;'>"
            "می‌توانم در فهم کد، بررسی خطاها و ساخت پروژه‌های پایتون کمکت کنم.</div>"
            "</div>"
        )

    def eventFilter(self, obj, ev):
        if obj is self.input and ev.type() == ev.Type.KeyPress:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not (ev.modifiers() & Qt.ShiftModifier):
                self._send()
                return True
        return super().eventFilter(obj, ev)

    def _send(self):
        text = self.input.toPlainText().strip()
        if text:
            self.input.clear()
            self.message_sent.emit(text)

    def add_message(self, role: str, text: str):
        user = role == "user"
        color = "#29231f" if user else "#191e24"
        border = "#754632" if user else "#303943"
        who = "شما" if user else "دستیار"
        body = html.escape(text).replace("\n", "<br>")
        direction = "rtl"
        self.view.append(
            f"<div dir='{direction}' style='background:{color};border:1px solid {border};"
            "border-radius:13px;padding:13px 16px;margin:10px 4px;"
            "line-height:1.9;'>"
            f"<div style='color:#d97757;font-size:11px;font-weight:700;margin-bottom:5px;'>{who}</div>"
            f"<div style='color:#e1e2e9;'>{body}</div></div>"
        )
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())

    def clear(self):
        self._show_welcome()
