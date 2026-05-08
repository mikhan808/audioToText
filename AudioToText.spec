# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
import shutil

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules


project_dir = Path(SPECPATH)

datas = []
binaries = []
hiddenimports = []

datas += collect_data_files("whisper")
datas += collect_data_files("faster_whisper")
hiddenimports += collect_submodules("whisper")
hiddenimports += collect_submodules("faster_whisper")
hiddenimports += collect_submodules("ctranslate2")
hiddenimports += collect_submodules("tiktoken_ext")
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")

models_dir = project_dir / "models"
if models_dir.exists():
    for model_file in models_dir.glob("*.pt"):
        datas.append((str(model_file), "models"))
    for model_path in models_dir.iterdir():
        if model_path.is_dir():
            datas.append((str(model_path), f"models/{model_path.name}"))


def add_binary_from_path(name: str) -> None:
    candidates = [
        shutil.which(name),
        str(Path(r"C:\ffmpeg\bin") / name),
        str(project_dir / name),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            binaries.append((str(Path(candidate)), "."))
            return
    raise FileNotFoundError(f"{name} not found. Install ffmpeg or place {name} in the project directory.")


add_binary_from_path("ffmpeg.exe")
add_binary_from_path("ffprobe.exe")


a = Analysis(
    [str(project_dir / "gui.py")],
    pathex=[str(project_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AudioToText",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory=".",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="AudioToText",
)
