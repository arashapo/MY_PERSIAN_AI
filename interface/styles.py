"""Windows 11 Fluent / Mica inspired dark theme."""
BG = "#101418"
SURFACE_LOWEST = "#0b0e13"
SURFACE_LOW = "#191c21"
SURFACE = "#1d2025"
SURFACE_HIGH = "#272a2f"
SURFACE_HIGHEST = "#32353a"
ACCENT = "#d97757"
ACCENT_HOVER = "#e58a6c"
TEXT = "#e1e2e9"
MUTED = "#a39a98"
BORDER = "rgba(255,255,255,0.08)"
GREEN = "#78c99a"

DARK_QSS = f"""
* {{
    font-family: 'Vazirmatn', 'Segoe UI', 'Tahoma';
    font-size: 10pt;
    color: {TEXT};
}}
QMainWindow, QDialog, QWidget {{
    background: {BG};
}}
QMainWindow {{
    border: 1px solid rgba(255,255,255,0.06);
}}
QToolBar {{
    background: rgba(25,28,33,0.97);
    border: none;
    border-bottom: 1px solid {BORDER};
    spacing: 8px;
    padding: 8px 14px;
    min-height: 42px;
}}
QToolBar::separator {{
    background: rgba(255,255,255,0.10);
    width: 1px;
    margin: 5px 8px;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 7px 10px;
    color: #c9c4c2;
}}
QToolButton:hover {{
    background: {SURFACE_HIGH};
    border-color: {BORDER};
    color: {TEXT};
}}
QToolButton:pressed {{ background: {SURFACE_HIGHEST}; }}
QDockWidget {{
    color: {TEXT};
    font-weight: 600;
    border: none;
}}
QDockWidget::title {{
    background: rgba(25,28,33,0.92);
    border-bottom: 1px solid {BORDER};
    padding: 13px 14px;
    text-align: right;
}}
QDockWidget > QWidget {{
    background: rgba(25,28,33,0.82);
}}
QTextBrowser, QPlainTextEdit, QLineEdit, QListWidget, QTreeView, QTableWidget {{
    background: {SURFACE};
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 11px;
    padding: 8px;
    selection-background-color: #663c2b;
    selection-color: {TEXT};
}}
QTextBrowser {{
    padding: 14px;
}}
QPlainTextEdit, QLineEdit {{
    background: #171a1f;
    border: 1px solid rgba(255,255,255,0.10);
}}
QPlainTextEdit:focus, QLineEdit:focus {{
    border: 1px solid rgba(217,119,87,0.75);
}}
QListWidget::item, QTreeView::item {{
    padding: 7px 8px;
    border-radius: 7px;
}}
QListWidget::item:hover, QTreeView::item:hover {{
    background: rgba(255,255,255,0.05);
}}
QListWidget::item:selected, QTreeView::item:selected {{
    background: rgba(217,119,87,0.20);
    color: #ffd7c9;
}}
QPushButton {{
    background: {SURFACE_HIGH};
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 9px;
    padding: 8px 15px;
    color: {TEXT};
}}
QPushButton:hover {{
    background: {SURFACE_HIGHEST};
    border-color: rgba(255,255,255,0.14);
}}
QPushButton:pressed {{ background: #3a3030; }}
QPushButton:disabled {{ color: #62666e; background: #202329; }}
QPushButton#primary {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
    color: #25110b;
    font-weight: 700;
}}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#danger {{
    background: #8e343b;
    border: none;
    color: white;
}}
QPushButton#ghost {{
    background: transparent;
    border: 1px solid transparent;
    color: #bcb7b5;
}}
QPushButton#ghost:hover {{
    background: rgba(255,255,255,0.06);
    border-color: {BORDER};
}}
QProgressBar {{
    background: #292d34;
    border: none;
    border-radius: 5px;
    text-align: center;
    height: 8px;
    color: {TEXT};
    font-size: 8pt;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#brand {{
    color: #f2e7e2;
    font-size: 13pt;
    font-weight: 700;
    letter-spacing: 1px;
}}
QLabel#eyebrow {{
    color: {ACCENT};
    font-size: 9pt;
    font-weight: 700;
}}
QStatusBar {{
    background: {SURFACE_LOWEST};
    border-top: 1px solid {BORDER};
    color: #a9a5a4;
    min-height: 27px;
}}
QStatusBar::item {{ border: none; }}
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: rgba(255,255,255,0.17);
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: rgba(255,255,255,0.30); }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; height: 0; }}
QHeaderView::section {{
    background: {SURFACE_HIGH};
    color: #d6ceca;
    border: none;
    padding: 8px;
}}
QCheckBox {{ spacing: 8px; }}
QMenu {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    padding: 5px;
}}
QMenu::item {{ padding: 7px 24px; border-radius: 5px; }}
QMenu::item:selected {{ background: rgba(217,119,87,0.22); }}
"""
