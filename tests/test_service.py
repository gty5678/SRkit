import asyncio
import io
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from srkit.app import create_app
from srkit.config import Settings, load_settings
from srkit.engine import Engine


def png(size=(12, 8), alpha=97):
    buffer = io.BytesIO()
    Image.new("RGBA", size, (120, 60, 10, alpha)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path):
    for suffix in ("param", "bin"):
        (tmp_path / f"realesrgan-x4plus.{suffix}").write_bytes(b"test")
    return Settings(engine=Path(sys.executable), models=tmp_path, token="test-secret")


@pytest.fixture
def client(settings, monkeypatch):
    async def fake_run(self, source, output, disconnected):
        with Image.open(source) as image:
            image.resize((image.width * 4, image.height * 4)).save(output)

    monkeypatch.setattr(Engine, "run", fake_run)
    with TestClient(create_app(settings)) as instance:
        yield instance


def upload(client, data=None, token="test-secret", scale=None):
    return client.post(
        "/v1/upscale",
        params={} if scale is None else {"scale": scale},
        files={"image": ("image.png", png() if data is None else data, "image/png")},
        headers={"Authorization": f"Bearer {token}"},
    )


@pytest.mark.parametrize(("scale", "size"), [(None, (24, 16)), (3, (36, 24))])
def test_contract_and_alpha(client, scale, size):
    response = upload(client, scale=scale)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"
    with Image.open(io.BytesIO(response.content)) as image:
        assert image.size == size
        assert image.getpixel((0, 0))[3] == 97


def test_errors(client):
    assert upload(client, token="wrong").status_code == 401
    assert upload(client, data=b"not an image").status_code == 400
    assert upload(client, data=b"").status_code == 400
    response = upload(client, scale=4)
    assert response.status_code == 422
    assert response.json()["error"]["message"] == "Scale must be 2 or 3"
    response = client.post(
        "/v1/upscale", headers={"Authorization": "Bearer test-secret"}
    )
    assert response.status_code == 422
    assert "message" in response.json()["error"]


def test_limits(settings):
    with TestClient(create_app(replace(settings, max_upload=10))) as client:
        assert upload(client).status_code == 413
        assert upload(client, data=b"x" * 70000).status_code == 413
    with TestClient(create_app(replace(settings, max_input_pixels=20))) as client:
        assert upload(client).status_code == 413
    # 2x still needs the 4x model's intermediate image budget.
    with TestClient(create_app(replace(settings, max_output_pixels=1000))) as client:
        assert upload(client).status_code == 413


def test_missing_runtime(settings):
    with TestClient(
        create_app(replace(settings, engine=Path("/missing/worker")))
    ) as client:
        assert client.get("/health").json()["status"] == "not_ready"
        assert upload(client).status_code == 503


def test_queue_and_cancellation(settings, monkeypatch):
    async def scenario():
        worker = Engine(replace(settings, max_pending=1))
        entered = asyncio.Event()

        async def run(source, output, disconnected):
            entered.set()
            await asyncio.Event().wait()

        async def disconnected():
            return False

        monkeypatch.setattr(worker, "run", run)
        task = asyncio.create_task(worker.process(png(), 2, disconnected))
        await entered.wait()
        with pytest.raises(HTTPException) as error:
            await worker.process(png(), 2, disconnected)
        assert error.value.status_code == 429
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker.pending == 0
        assert not worker.lock.locked()

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fake executable fixture")
@pytest.mark.parametrize(
    "behavior,status",
    [("success", 200), ("fail", 502), ("sleep", 504), ("wrong_size", 502)],
)
def test_native_worker_lifecycle(settings, tmp_path, behavior, status):
    worker = tmp_path / "worker"
    worker.write_text(
        f"#!{sys.executable}\n"
        + "import sys, time\nfrom PIL import Image\n"
        + f"behavior = {behavior!r}\n"
        + "assert sys.argv[sys.argv.index('-g')+1] == '0'\n"
        + "if behavior == 'fail': sys.exit(7)\n"
        + "if behavior == 'sleep': time.sleep(10)\n"
        + "source = sys.argv[sys.argv.index('-i')+1]\noutput = sys.argv[sys.argv.index('-o')+1]\n"
        + "im = Image.open(source)\nfactor = 3 if behavior == 'wrong_size' else 4\n"
        + "im.resize((im.width*factor, im.height*factor)).save(output)\n"
    )
    worker.chmod(0o755)
    with TestClient(
        create_app(
            replace(settings, engine=worker, timeout=0.3 if behavior == "sleep" else 5)
        )
    ) as client:
        response = upload(client)
        assert response.status_code == status, response.text if status != 200 else ""
        assert client.app.state.engine.pending == 0
        assert not client.app.state.engine.lock.locked()


def test_config_relative_paths_and_gpu(tmp_path, monkeypatch):
    config = tmp_path / "service.toml"
    config.write_text('[engine]\nexecutable="worker"\nmodels="models"\ngpu=1\n')
    monkeypatch.setenv("SRKIT_TOKEN", "environment-token")
    settings, _ = load_settings(config)
    assert settings.engine == tmp_path / "worker"
    assert settings.token == "environment-token"
    assert settings.gpu == 1
    with pytest.raises(ValueError):
        replace(settings, gpu=-1)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX native executable fixture")
def test_disconnect_terminates_native_worker(settings, tmp_path):
    pid_file = tmp_path / "worker.pid"
    worker_file = tmp_path / "sleeping-worker"
    worker_file.write_text(
        f"#!{sys.executable}\nimport os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(20)\n"
    )
    worker_file.chmod(0o755)

    async def scenario():
        async def disconnected():
            return pid_file.exists() and bool(pid_file.read_text().strip())

        worker = Engine(replace(settings, engine=worker_file, timeout=5))
        with pytest.raises(HTTPException) as error:
            await worker.process(png(), 2, disconnected)
        assert error.value.status_code == 499
        assert worker.pending == 0
        assert not worker.lock.locked()
        pid = int(pid_file.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    asyncio.run(scenario())


def test_malformed_multipart_error(client):
    response = client.post(
        "/v1/upscale",
        content=b"broken",
        headers={
            "Content-Type": "multipart/form-data",
            "Authorization": "Bearer test-secret",
        },
    )
    assert response.status_code == 400
    assert "message" in response.json()["error"]


def test_hat_backend_health_and_contract(settings, monkeypatch):
    import importlib.util

    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in {"torch", "spandrel"} else original(name),
    )
    hat = replace(settings, backend="pytorch", model="Real_HAT_GAN_SRx4")
    assert not hat.ready
    (hat.models / "Real_HAT_GAN_SRx4.pth").write_bytes(b"test")
    assert hat.ready

    async def fake_run(self, source, output, disconnected):
        with Image.open(source) as image:
            image.resize((image.width * 4, image.height * 4)).save(output)

    monkeypatch.setattr(Engine, "run", fake_run)
    with TestClient(create_app(hat)) as client:
        assert client.get("/health").json() == {
            "status": "ready",
            "backend": "pytorch",
            "model": "Real_HAT_GAN_SRx4",
        }
        response = upload(client)
        assert response.status_code == 200
        with Image.open(io.BytesIO(response.content)) as image:
            assert image.size == (24, 16)
            assert image.getpixel((0, 0))[3] == 97


def test_hat_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[engine]\nbackend="pytorch"\nmodel="Real_HAT_GAN_SRx4"\n'
        'executable="python"\ndevice="mps"\ntile=128\n'
    )
    settings, _ = load_settings(path)
    assert settings.backend == "pytorch"
    assert settings.engine == tmp_path / "python"
    assert settings.device == "mps"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX virtualenv symlink")
def test_config_preserves_virtualenv_interpreter(tmp_path):
    interpreter = tmp_path / "python"
    interpreter.symlink_to(sys.executable)
    config = tmp_path / "config.toml"
    config.write_text('[engine]\nbackend="pytorch"\nexecutable="python"\n')
    settings, _ = load_settings(config)
    assert settings.engine == interpreter
    assert settings.engine != interpreter.resolve()
