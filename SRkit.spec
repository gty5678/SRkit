# Build natively on each target OS/architecture.
import argparse
import sys
from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis
from PyInstaller.utils.hooks import (
    PY_DYLIB_PATTERNS,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

parser = argparse.ArgumentParser()
parser.add_argument("--backend", choices=("hat", "ncnn"), default="ncnn")
hat = parser.parse_args().backend == "hat"
root = Path(sys.argv[0]).resolve().parent
excludes = ["tkinter", "PyQt6", "PySide6", "tensorflow"]
if not hat:
    excludes += ["srkit.hat_worker", "torch", "torchvision", "spandrel"]

a = Analysis(
    [str(root / "run_service.py")],
    pathex=[str(root / "src")],
    hiddenimports=collect_submodules("uvicorn"),
    datas=copy_metadata("spandrel", recursive=True) if hat else [],
    # TorchVision loads these native extensions by filename at runtime.
    binaries=collect_dynamic_libs(
        "torchvision", search_patterns=[*PY_DYLIB_PATTERNS, "*.so", "*.pyd"]
    )
    if hat
    else [],
    excludes=excludes,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SRkit", console=True)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="SRkit")
