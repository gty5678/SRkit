"""Install an official Real-ESRGAN ncnn archive (no Python ML runtime)."""

import argparse
import json
import platform
import shutil
import stat
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RELEASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"


def install(archive, destination, windows):
    executable = "realesrgan-ncnn-vulkan" + (".exe" if windows else "")
    with tempfile.TemporaryDirectory(prefix="srkit-install-") as temp:
        root = Path(temp)
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                path = (root / entry.filename).resolve()
                if not path.is_relative_to(root.resolve()) or stat.S_ISLNK(
                    entry.external_attr >> 16
                ):
                    raise ValueError("Unsafe path in engine archive")
            bundle.extractall(root)
        matches = list(root.rglob(executable))
        if len(matches) != 1:
            raise ValueError("Archive must contain exactly one matching executable")
        source = matches[0].parent
        for suffix in ("param", "bin"):
            if not (source / "models" / f"realesrgan-x4plus.{suffix}").is_file():
                raise ValueError("Archive is missing the photo model")
        if destination.exists():
            raise ValueError(f"{destination} exists; choose an empty destination")
        shutil.copytree(source, destination)
        (destination / executable).chmod(0o755)
    print(
        f"Installed {destination}; verify OS/CPU architecture and Vulkan driver before serving."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Already downloaded official zip")
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime",
    )
    args = parser.parse_args()
    system = platform.system()
    if system not in ("Windows", "Darwin"):
        parser.error("This installer targets Windows and macOS")
    if args.archive:
        install(args.archive, args.destination.resolve(), system == "Windows")
    else:
        name = (
            "realesrgan-ncnn-vulkan-20220424-"
            + ("windows" if system == "Windows" else "macos")
            + ".zip"
        )
        print(f"Downloading {RELEASE + name}")
        with tempfile.TemporaryDirectory(prefix="srkit-download-") as temp:
            archive = Path(temp) / name

            def download(url, headers=None):
                request = urllib.request.Request(
                    url, headers=headers or {"User-Agent": "SRkit"}
                )
                with (
                    urllib.request.urlopen(request, timeout=30) as response,
                    archive.open("wb") as target,
                ):
                    shutil.copyfileobj(response, target)

            try:
                download(RELEASE + name)
            except (urllib.error.URLError, TimeoutError):
                # Official API fallback for networks unable to reach github.com.
                request = urllib.request.Request(
                    "https://api.github.com/repos/xinntao/Real-ESRGAN/releases/tags/v0.2.5.0",
                    headers={"User-Agent": "SRkit"},
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    release = json.load(response)
                asset = next(item for item in release["assets"] if item["name"] == name)
                download(
                    asset["url"],
                    {"User-Agent": "SRkit", "Accept": "application/octet-stream"},
                )
            install(archive, args.destination.resolve(), system == "Windows")


if __name__ == "__main__":
    main()
