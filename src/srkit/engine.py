import asyncio
import io
import logging
import os
import sys
import tempfile
import warnings
from pathlib import Path

from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings

log = logging.getLogger("srkit")


async def image_work(function, *args):
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class Engine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = asyncio.Lock()
        self.pending = 0

    async def process(self, data: bytes, scale: int, disconnected):
        s = self.settings
        if not s.ready:
            raise HTTPException(
                503, "Inference engine, dependencies or model files are missing"
            )
        if self.pending >= s.max_pending:
            raise HTTPException(429, "GPU queue is full; retry later")
        self.pending += 1
        acquired = False
        try:
            try:
                await asyncio.wait_for(self.lock.acquire(), s.queue_timeout)
                acquired = True
            except TimeoutError:
                raise HTTPException(429, "GPU queue wait timed out") from None
            if await disconnected():
                raise HTTPException(499, "Client disconnected")
            # Decode, normalize EXIF and write temporary files off the event loop.
            with tempfile.TemporaryDirectory(prefix="srkit-") as temp:
                folder = Path(temp)
                size, alpha = await image_work(
                    self.prepare, data, folder / "input.png", scale
                )
                await self.run(
                    folder / "input.png", folder / "output.png", disconnected
                )
                return await image_work(
                    self.finish, folder / "output.png", size, alpha, scale
                )
        finally:
            if acquired:
                self.lock.release()
            self.pending -= 1

    def prepare(self, data, path, scale):
        s = self.settings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as source:
                    if (
                        source.format not in {"PNG", "JPEG", "WEBP"}
                        or getattr(source, "n_frames", 1) != 1
                    ):
                        raise HTTPException(415, "Use a still PNG, JPEG or WebP image")
                    width, height = source.size
                    # Both backends infer at 4x before resizing to the requested output.
                    if (
                        width * height > s.max_input_pixels
                        or width * height * 16 > s.max_output_pixels
                        or max(width, height) * 4 > s.max_output_side
                    ):
                        raise HTTPException(413, "Image exceeds inference pixel limits")
                    source.load()
                    image = ImageOps.exif_transpose(source).convert("RGBA")
            alpha = image.getchannel("A")
            image.convert("RGB").save(path, format="PNG")
            return image.size, alpha
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):
            raise HTTPException(400, "Invalid or unsafe image") from None

    async def run(self, source, output, disconnected):
        s = self.settings
        args = [
            str(s.engine),
            "-i",
            str(source),
            "-o",
            str(output),
            "-m",
            str(s.models),
            "-n",
            s.model,
            "-s",
            "4",
            "-t",
            str(s.tile),
            "-g",
            str(s.gpu),
            "-j",
            "1:1:1",
            "-f",
            "png",
        ]
        frozen = getattr(sys, "frozen", False)
        bundled_worker = (
            frozen and s.backend == "pytorch" and s.engine == Path(sys.executable)
        )
        if s.backend == "pytorch":
            worker = (
                "--hat-worker"
                if bundled_worker
                else str(Path(__file__).with_name("hat_worker.py"))
            )
            args = [
                str(s.engine),
                worker,
                "--input",
                str(source),
                "--output",
                str(output),
                "--model",
                str(s.models / f"{s.model}.pth"),
                "--tile",
                str(s.tile),
                "--device",
                s.device,
            ]
        env = os.environ.copy()
        # Avoid injecting PyInstaller's private libraries into the native worker.
        if not bundled_worker:
            if "LD_LIBRARY_PATH_ORIG" in env:
                env["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH_ORIG"]
            else:
                env.pop("LD_LIBRARY_PATH", None)
        # Frozen Windows apps change the inherited DLL search directory.
        # The worker must resolve its own Vulkan DLLs rather than bundled Python DLLs.
        frozen_windows = os.name == "nt" and frozen and not bundled_worker
        if frozen_windows:
            import ctypes

            ctypes.windll.kernel32.SetDllDirectoryW(None)
        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=None,
                env=env,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
        except OSError:
            log.exception("Could not start inference worker")
            raise HTTPException(503, "Could not start inference engine") from None
        finally:
            if frozen_windows:
                ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
        try:
            deadline = asyncio.get_running_loop().time() + s.timeout
            while process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), 0.2)
                except TimeoutError:
                    if await disconnected():
                        raise HTTPException(499, "Client disconnected")
                    if asyncio.get_running_loop().time() >= deadline:
                        raise HTTPException(504, "Inference timed out")
            if process.returncode != 0:
                raise HTTPException(
                    502,
                    "Inference failed; check server worker log, device and model compatibility",
                )
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    def finish(self, path, size, alpha, scale):
        try:
            with Image.open(path) as source:
                if source.size != (size[0] * 4, size[1] * 4):
                    raise HTTPException(
                        502, "Engine returned unexpected image dimensions"
                    )
                image = source.convert("RGB")
            target = (size[0] * scale, size[1] * scale)
            if image.size != target:
                image = image.resize(target, Image.Resampling.LANCZOS)
            image.putalpha(alpha.resize(target, Image.Resampling.LANCZOS))
            result = io.BytesIO()
            image.save(result, format="PNG")
            return result.getvalue()
        except (OSError, ValueError):
            raise HTTPException(502, "Engine returned an invalid image") from None
