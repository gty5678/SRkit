import os
import sys
import tomllib
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import ClassVar

MODEL_NAME = "Real_HAT_GAN_SRx4"


@dataclass(frozen=True)
class Settings:
    engine: Path
    models: Path
    model: ClassVar[str] = MODEL_NAME
    backend: ClassVar[str] = "pytorch"
    device: str = "auto"
    tile: int = 128
    timeout: float = 600
    queue_timeout: float = 30
    max_upload: int = 20 * 1024 * 1024
    max_input_pixels: int = 4_000_000
    max_output_pixels: int = 64_000_000
    max_output_side: int = 8192
    max_pending: int = 4

    def __post_init__(self):
        if self.device not in {"auto", "mps", "cuda", "cpu"}:
            raise ValueError("Unsupported PyTorch device")
        if self.tile < 32:
            raise ValueError("Tile must be >= 32")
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
    def model_path(self):
        return self.models / f"{self.model}.pth"

    @property
    def ready(self):
        return (
            self.engine.is_file()
            and self.model_path.is_file()
            and find_spec("torch") is not None
            and find_spec("spandrel") is not None
        )


def load_settings(path: Path | None):
    frozen = getattr(sys, "frozen", False)
    base = (
        Path(sys.executable).parent if frozen else Path(__file__).resolve().parents[2]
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
        return Path(os.path.abspath(base / value))

    settings = Settings(
        engine=Path(sys.executable)
        if frozen
        else absolute(engine.get("executable", sys.executable)),
        models=Path(sys._MEIPASS) / "runtime" / "models"
        if frozen
        else absolute(engine.get("models", "runtime/models")),
        device=engine.get("device", "auto"),
        tile=int(engine.get("tile", 128)),
        **data.get("limits", {}),
    )
    return settings, server
