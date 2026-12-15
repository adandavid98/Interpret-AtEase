# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "whisperlivekit" / "interpreter" / "ui.html"), "whisperlivekit/interpreter"),
    (str(ROOT / "whisperlivekit" / "interpreter" / "favicon.png"), "whisperlivekit/interpreter"),
    (str(ROOT / "whisperlivekit" / "silero_vad_models" / "silero_vad_16k_op15.onnx"), "whisperlivekit/silero_vad_models"),
    (str(ROOT / "LICENSE"), "."),
]
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "websockets.legacy",
    "websockets.legacy.server",
    "scipy.signal",
    "transformers.models.marian",
    "transformers.models.nllb",
    "sentencepiece",
    "sacremoses",
    "pyaudiowpatch",
    "sqlite3",
]

hiddenimports += collect_submodules("whisperlivekit.interpreter")

for pkg in ("sherpa_onnx", "onnxruntime", "ctranslate2", "pyaudiowpatch", "sentencepiece", "sacremoses"):
    binaries += collect_dynamic_libs(pkg)
    datas += collect_data_files(pkg, include_py_files=False)

excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "faster_whisper",
    "librosa",
    "llvmlite",
    "numba",
    "av",
    "sklearn",
    "sympy",
    "matplotlib",
    "tkinter",
    "pytest",
    "IPython",
]

a = Analysis(
    [str(ROOT / "packaging" / "run_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Interpret-AtEase",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    icon=str(ROOT / "packaging" / "assets" / "interpret_atease.ico"),
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Interpret-AtEase",
)
