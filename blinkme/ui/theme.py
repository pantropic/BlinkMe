"""Palette-aware theme helpers supporting light mode, dark mode, and high-DPI."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

def apply_base_theme(app: QApplication) -> None:
    """Use native Fusion style so OS light/dark palette is respected cleanly."""
    app.setStyle("Fusion")
    app.setStyleSheet(
        """
        QGroupBox {
            font-weight: 600;
            border: 1px solid palette(mid);
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px;
        }
        QPushButton {
            padding: 6px 14px;
            border-radius: 4px;
        }
        """
    )
