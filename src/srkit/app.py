import asyncio
import secrets
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .engine import Engine


def error_response(status, message):
    return JSONResponse(
        {"error": {"code": status, "message": message}}, status_code=status
    )


class RequestGuard:
    """Bound the complete multipart body before the multipart parser allocates it."""

    def __init__(self, app, settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/v1/upscale":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if self.settings.token and not secrets.compare_digest(
            headers.get(b"authorization", b""),
            ("Bearer " + self.settings.token).encode(),
        ):
            return await error_response(401, "Invalid bearer token")(
                scope, receive, send
            )
        limit = self.settings.max_upload + 64 * 1024
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError
        except ValueError:
            return await error_response(400, "Invalid Content-Length")(
                scope, receive, send
            )
        if length > limit:
            return await error_response(413, "Upload too large")(scope, receive, send)
        body = bytearray()
        try:
            async with asyncio.timeout(30):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    body.extend(message.get("body", b""))
                    if len(body) > limit:
                        return await error_response(413, "Upload too large")(
                            scope, receive, send
                        )
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            return await error_response(408, "Upload timed out")(scope, receive, send)
        first = True

        async def replay():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def create_app(settings: Settings, engine=None):
    from starlette.requests import Request

    app = FastAPI(title="SRkit", version="0.1.0", docs_url=None, redoc_url=None)
    worker = engine or Engine(settings)
    app.state.engine = worker
    app.add_middleware(RequestGuard, settings=settings)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, exc):
        return error_response(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        if any(error["loc"] == ("query", "scale") for error in exc.errors()):
            return error_response(422, "Scale must be 2 or 3")
        return error_response(422, "Expected one image file")

    @app.get("/health")
    async def health():
        return {
            "status": "ready" if settings.ready else "not_ready",
            "backend": settings.backend,
            "model": settings.model,
        }

    @app.post("/v1/upscale", responses={200: {"content": {"image/png": {}}}})
    async def upscale(
        request: Request,
        image: Annotated[UploadFile, File()],
        scale: Annotated[int, Query(ge=2, le=3)] = 2,
    ):
        try:
            data = await image.read(settings.max_upload + 1)
            if len(data) > settings.max_upload:
                raise HTTPException(413, "Image file too large")
            if not data:
                raise HTTPException(400, "Empty image")
            result = await worker.process(data, scale, request.is_disconnected)
            return Response(
                result, media_type="image/png", headers={"Cache-Control": "no-store"}
            )
        finally:
            await image.close()

    return app
