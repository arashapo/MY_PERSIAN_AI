"""Dark, light-weight, Windows-11-style theme."""

BG = "#1b1d23"
PANEL = "#23262e"
ACCENT = "#4c9aff"
TEXT = "#e6e8ee"
MUTED = "#8b91a1"

DARK_QSS = f"""
* {{ font-family: 'Vazirmatn', 'Segoe UI', 'Tahoma'; font-size: 10.5pt; color: {TEXT}; }}
QMainWindow, QDialog, QWidget {{ background: {BG}; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {PANEL}; padding: 6px; border-radius: 6px; }}
QTextBrowser, QPlainTextEdit, QLineEdit, QListWidget, QTreeView, QTableWidget {{
    background: {PANEL}; border: 1px solid #323644; border-radius: 8px; padding: 4px;
}}
QPushButton {{ background: #2d313c; border: 1px solid #3a3f4e; border-radius: 8px; padding: 6px 14px; }}
QPushButton:hover {{ background: #383d4b; }}
QPushButton:pressed {{ background: {ACCENT}; }}
QPushButton:disabled {{ color: #5b6070; }}
QPushButton#primary {{ background: {ACCENT}; border: none; color: white; }}
QPushButton#danger {{ background: #b5444f; border: none; }}
QProgressBar {{ background: {PANEL}; border: none; border-radius: 6px; text-align: center; height: 14px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 6px; }}
QLabel#muted {{ color: {MUTED}; }}
QToolBar {{ background: {PANEL}; border: none; spacing: 6px; padding: 4px; }}
QStatusBar {{ background: {PANEL}; }}
QCheckBox {{ spacing: 8px; }}
"""
