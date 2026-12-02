"""Build an SRkit distribution for the current OS and architecture."""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def runtime_files(backend, runtime):
    if backend == "hat":
        return [Path("models/Real_HAT_GAN_SRx4.pth")]

    suffix = ".exe" if sys.platform == "win32" else ""
    files = [
        Path(f"realesrgan-ncnn-vulkan{suffix}"),
        Path("models/realesrgan-x4plus.param"),
        Path("models/realesrgan-x4plus.bin"),
    ]
    files.extend(
        path.relative_to(runtime)
        for path in runtime.glob("*")
        if path.is_file()
        and (
            path.suffix.lower() in {".dll", ".dylib", ".so"}
            or ".so." in path.name
            or path.name.lower().startswith(("license", "copying", "notice"))
        )
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hat", "ncnn"), default="hat")
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime")
    args = parser.parse_args()

    if importlib.util.find_spec("PyInstaller") is None:
        parser.error("Install the dev dependencies with uv before packaging.")
    if args.backend == "hat" and any(
        importlib.util.find_spec(module) is None
        for module in ("torch", "torchvision", "spandrel")
    ):
        parser.error("Install the HAT dependencies with uv run --extra hat.")
    runtime = args.runtime.resolve()
    files = runtime_files(args.backend, runtime)
    for relative in files:
        if not (runtime / relative).is_file():
            parser.error(f"Missing runtime file: {runtime / relative}")
    if args.backend == "ncnn" and not os.access(runtime / files[0], os.X_OK):
        parser.error(f"Engine is not executable: {runtime / files[0]}")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    destination = dist / f"SRkit-{args.backend}"
    with tempfile.TemporaryDirectory(prefix=".srkit-build-", dir=dist) as temp:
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
                str(staging / "build"),
                str(ROOT / "SRkit.spec"),
                "--",
                "--backend",
                args.backend,
            ],
            cwd=ROOT,
            check=True,
        )
        package = staging / "SRkit"
        for relative in files:
            target = package / "runtime" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(runtime / relative, target)
        if args.backend == "hat":
            shutil.copy2(ROOT / "config.hat.toml", package / "config.toml")

        executable = "SRkit.exe" if sys.platform == "win32" else "SRkit"
        subprocess.run([str(package / executable), "--help"], cwd=staging, check=True)
        if args.backend == "hat":
            subprocess.run(
                [str(package / executable), "--hat-worker", "--help"],
                cwd=staging,
                check=True,
            )
        if destination.exists():
            backup = staging / "previous"
            destination.rename(backup)
            try:
                package.rename(destination)
            except OSError:
                backup.rename(destination)
                raise
        else:
            package.rename(destination)
    print(f"Package: {destination / executable}")


if __name__ == "__main__":
    main()
