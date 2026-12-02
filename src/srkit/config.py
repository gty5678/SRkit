import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    engine: Path
    models: Path
    model: str = "realesrgan-x4plus"
    backend: str = "ncnn-vulkan"
    device: str = "auto"
    gpu: int = 0
    tile: int = 256
    token: str = ""
    timeout: float = 180
    queue_timeout: float = 30
    max_upload: int = 20 * 1024 * 1024
    max_input_pixels: int = 4_000_000
    max_output_pixels: int = 64_000_000
    max_output_side: int = 8192
    max_pending: int = 4

    def __post_init__(self):
        if self.backend not in {"ncnn-vulkan", "pytorch"}:
            raise ValueError("Unsupported backend")
        if self.device not in {"auto", "mps", "cuda", "cpu"}:
            raise ValueError("Unsupported PyTorch device")
        if self.gpu < 0 or self.tile < 32:
            raise ValueError("Vulkan GPU id must be >= 0; tile must be >= 32")
        if not self.model or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for c in self.model
        ):
            raise ValueError("Invalid model name")
        if any(
            value <= 0
            for value in (
                self.timeout,
                self.queue_timeout,
                self.max_upload,
                self.max_input_pixels,
                self.max_output_pixels,
                self.max_output_side,
                self.max_pending,
            )
        ):
            raise ValueError("Limits and timeouts must be positive")

    @property
    def ready(self):
        if self.backend == "pytorch":
            import importlib.util

            return (
                self.engine.is_file()
                and (self.models / f"{self.model}.pth").is_file()
                and importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("spandrel") is not None
            )
        return (
            self.engine.is_file()
            and os.access(self.engine, os.X_OK)
            and all(
                (self.models / f"{self.model}.{suffix}").is_file()
                for suffix in ("param", "bin")
            )
        )


def load_settings(path: Path | None):
    base = (
        Path(sys.executable).parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[2]
    )
    if path is None and (base / "config.toml").is_file():
        path = base / "config.toml"
    data = {}
    if path:
        path = path.resolve()
        with path.open("rb") as file:
            data = tomllib.load(file)
        base = path.parent
    server = data.get("server", {})
    engine = data.get("engine", {})

    def absolute(value):
        value = Path(value)
        return value if value.is_absolute() else Path(os.path.abspath(base / value))

    executable = (
        "realesrgan-ncnn-vulkan.exe"
        if sys.platform == "win32"
        else "realesrgan-ncnn-vulkan"
    )
    backend = engine.get("backend", "ncnn-vulkan")
    limits = data.get("limits", {})
    if backend == "pytorch":
        limits.setdefault("timeout", 600)
    default_engine = sys.executable if backend == "pytorch" else f"runtime/{executable}"
    settings = Settings(
        engine=absolute(engine.get("executable", default_engine)),
        models=absolute(engine.get("models", "runtime/models")),
        model=engine.get("model", "realesrgan-x4plus"),
        backend=backend,
        device=engine.get("device", "auto"),
        gpu=int(engine.get("gpu", 0)),
        tile=int(engine.get("tile", 256)),
        token=os.getenv("SRKIT_TOKEN", server.get("token", "")),
        **limits,
    )
    return settings, server
