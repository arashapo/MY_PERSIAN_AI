"""Human-reviewed UI for the local Python coding agent."""
from __future__ import annotations

import json
import html
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QPlainTextEdit, QTextBrowser, QVBoxLayout)

from coding.python_agent import AgentError, PythonAgent


class PythonAgentDialog(QDialog):
    def __init__(self, root: Path, settings: dict, backup_dir: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("برنامه‌نویس هوشمند پایتون")
        self.resize(900, 700)
        self.agent = PythonAgent(root, backup_dir, settings)
        self.plan_data = None
        layout = QVBoxLayout(self)
        self.lbl = QLabel(f"پروژه: {self.agent.root}\nمدل محلی: {self.agent.client.model} | Ollama: {self.agent.client.base_url}")
        self.lbl.setWordWrap(True)
        layout.addWidget(self.lbl)
        self.request = QPlainTextEdit()
        self.request.setPlaceholderText("به فارسی توضیح بده چه برنامه‌ای بسازم یا چه خطایی را بررسی کنم…")
        self.request.setMaximumHeight(110)
        layout.addWidget(self.request)
        row = QHBoxLayout()
        self.btn_plan = QPushButton("تحلیل و تهیه طرح")
        self.btn_apply = QPushButton("تأیید و اعمال فایل‌ها")
        self.btn_apply.setEnabled(False)
        self.btn_run = QPushButton("اجرای دستورهای پیشنهادی")
        self.btn_run.setEnabled(False)
        self.btn_search = QPushButton("جست‌وجوی اینترنتی")
        for b in (self.btn_plan, self.btn_apply, self.btn_run, self.btn_search):
            row.addWidget(b)
        layout.addLayout(row)
        self.output = QTextBrowser()
        self.output.setOpenExternalLinks(True)
        layout.addWidget(self.output, 1)
        self.btn_plan.clicked.connect(self.make_plan)
        self.btn_apply.clicked.connect(self.apply_plan)
        self.btn_run.clicked.connect(self.run_commands)
        self.btn_search.clicked.connect(self.search_web)

    def make_plan(self):
        self.btn_plan.setEnabled(False)
        self.output.setPlainText("در حال بررسی پروژه و ارتباط با مدل محلی…")
        try:
            self.plan_data = self.agent.plan(self.request.toPlainText())
            p = self.plan_data
            lines = [p["summary"], "", "فایل‌های پیشنهادی:"]
            lines += [f"• {x['path']} ({len(x['content'])} نویسه)" for x in p["files"]] or ["• فایلی پیشنهاد نشده"]
            lines += ["", "دستورات پیشنهادی:"] + [f"• {x}" for x in p["commands"]]
            if p["search_query"]:
                lines += ["", "عبارت جست‌وجو: " + p["search_query"]]
            lines += ["", "یادداشت‌ها:"] + [f"• {x}" for x in p["notes"]]
            self.output.setPlainText("\n".join(lines))
            self.btn_apply.setEnabled(bool(p["files"]))
            self.btn_run.setEnabled(bool(p["commands"]))
        except Exception as exc:
            self.plan_data = None
            self.output.setPlainText(str(exc))
            QMessageBox.warning(self, "خطا", str(exc))
        finally:
            self.btn_plan.setEnabled(True)

    def apply_plan(self):
        if not self.plan_data or not self.plan_data["files"]:
            return
        if QMessageBox.question(self, "تأیید تغییرات",
                "فایل‌های نمایش‌داده‌شده ایجاد یا ویرایش شوند؟\nبرای فایل‌های موجود نسخه پشتیبان ساخته می‌شود. هیچ فایلی حذف نمی‌شود.",
                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            changed = self.agent.apply_plan(self.plan_data)
            self.output.append("\n\nتغییرات اعمال‌شده:\n" + "\n".join(changed))
            self.btn_apply.setEnabled(False)
        except Exception as exc:
            QMessageBox.critical(self, "اعمال تغییر ناموفق", str(exc))

    def run_commands(self):
        if not self.plan_data:
            return
        command = self.plan_data["commands"]
        if QMessageBox.question(self, "تأیید اجرای دستور",
                "فقط دستورات تشخیصی/تستی محدود اجرا می‌شوند:\n" + "\n".join(command) +
                "\n\nادامه؟", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        reports = []
        for cmd in command:
            try:
                r = self.agent.run_command(cmd)
                reports.append(f"$ {cmd}\nکد خروج: {r['returncode']}\n{r['stdout']}\n{r['stderr']}")
            except Exception as exc:
                reports.append(f"$ {cmd}\nخطا: {exc}")
        self.output.append("\n\nنتیجه اجرا:\n" + "\n\n".join(reports))

    def search_web(self):
        query = self.plan_data.get("search_query", "") if self.plan_data else self.request.toPlainText()
        if not query.strip():
            QMessageBox.information(self, "جست‌وجو", "ابتدا عبارت جست‌وجو را در درخواست یا طرح وارد کنید.")
            return
        if QMessageBox.question(self, "اجازه اینترنت",
                "عبارت جست‌وجو برای DuckDuckGo ارسال شود؟", QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            results = self.agent.research(query)
            lines = ['<p><a href="' + html.escape(x["url"], quote=True) + '">' + html.escape(x["title"]) + '</a></p>' for x in results]
            self.output.append("<hr><h3>نتایج جست‌وجو</h3>" + "".join(lines) if lines else "نتیجه‌ای پیدا نشد.")
        except Exception as exc:
            QMessageBox.warning(self, "جست‌وجو ناموفق", str(exc))
