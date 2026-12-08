# Build natively on each target OS/architecture.
import argparse
from pathlib import Path

from PyInstaller.building.api import EXE, PYZ
from PyInstaller.building.build_main import Analysis
from PyInstaller.utils.hooks import (
    PY_DYLIB_PATTERNS,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
model = parser.parse_args().model
# PyInstaller injects SPECPATH when it executes this spec.
root = Path(SPECPATH)  # noqa: F821

a = Analysis(
    [str(root / "run_service.py")],
    pathex=[str(root / "src")],
    hiddenimports=collect_submodules("uvicorn"),
    datas=[(str(model), "runtime/models"), *copy_metadata("spandrel", recursive=True)],
    # TorchVision loads these native extensions by filename at runtime.
    binaries=collect_dynamic_libs(
        "torchvision", search_patterns=[*PY_DYLIB_PATTERNS, "*.so", "*.pyd"]
    ),
    excludes=["tkinter", "PyQt6", "PySide6", "tensorflow"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name="SRkit",
    console=True,
    strip=False,
    upx=False,
)
