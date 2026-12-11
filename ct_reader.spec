# -*- mode: python ; coding: utf-8 -*-
# Спецификация PyInstaller для сборки CT Reader в Windows.
from PyInstaller.utils.hooks import collect_submodules

hidden = collect_submodules("scipy") + [
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_agg",
]

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=[],
    datas=[("demo_ct", "demo_ct"), ("demo_brain", "demo_brain")],
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "PySide6.QtWebEngineCore", "PySide6.Qt3DCore"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CT Reader",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="CT Reader",
)
