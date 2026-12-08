"""Build a single SRkit executable with the Real-HAT model embedded."""

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

from srkit.config import MODEL_NAME

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime")
    args = parser.parse_args()

    if importlib.util.find_spec("PyInstaller") is None:
        parser.error("Install the dev dependencies with uv before packaging.")
    if any(
        importlib.util.find_spec(module) is None
        for module in ("torch", "torchvision", "spandrel")
    ):
        parser.error("Install the HAT dependencies with uv run --extra hat.")
    model = args.runtime.resolve() / "models" / f"{MODEL_NAME}.pth"
    if not model.is_file():
        parser.error(f"Missing model: {model}")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    executable = "SRkit.exe" if sys.platform == "win32" else "SRkit"
    destination = dist / executable
    if destination.is_dir():
        parser.error(
            f"Move the previous directory-based package at {destination} first."
        )

    with tempfile.TemporaryDirectory(prefix="srkit-build-", dir=build) as temp:
        staging = Path(temp)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "PyInstaller",
                "--clean",
                "--noconfirm",
                "--distpath",
                str(staging),
                "--workpath",
                str(staging / "work"),
                str(ROOT / "SRkit.spec"),
                "--",
                "--model",
                str(model),
            ],
            cwd=ROOT,
            check=True,
        )
        package = staging / executable
        subprocess.run([str(package), "--help"], cwd=staging, check=True)
        package.replace(destination)
    print(f"Package: {destination}")


if __name__ == "__main__":
    main()
