"""Запуск CT Reader."""
import os
import sys


def _base_dir() -> str:
    """Каталог, относительно которого искать данные (рядом с .exe или с исходниками)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _resolve(arg: str) -> str:
    if os.path.isabs(arg):
        return arg
    for base in (_base_dir(), os.getcwd()):
        cand = os.path.join(base, arg)
        if os.path.exists(cand):
            return cand
    return arg


def main():
    from PySide6.QtWidgets import QApplication
    try:
        from .ctviewer_ui import MainWindow
    except ImportError:
        from ctviewer_ui import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("CT Reader")
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        p = _resolve(sys.argv[1])
        files = ([os.path.join(p, f) for f in sorted(os.listdir(p))]
                 if os.path.isdir(p) else [p])
        win.load(files)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
