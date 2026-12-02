import argparse
from pathlib import Path

import uvicorn

from .app import create_app
from .config import load_settings


def main():
    parser = argparse.ArgumentParser(
        description="SRkit: headless super-resolution service"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--ssl-certfile", type=Path)
    parser.add_argument("--ssl-keyfile", type=Path)
    args = parser.parse_args()
    settings, server = load_settings(args.config)
    host = args.host or server.get("host", "127.0.0.1")
    port = args.port or int(server.get("port", 8443))
    if host not in {"127.0.0.1", "::1", "localhost"} and not settings.token:
        parser.error("Set SRKIT_TOKEN before exposing the service to a network")
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("Supply both --ssl-certfile and --ssl-keyfile")
    uvicorn.run(
        create_app(settings),
        host=host,
        port=port,
        workers=1,
        limit_concurrency=16,
        ssl_certfile=str(args.ssl_certfile) if args.ssl_certfile else None,
        ssl_keyfile=str(args.ssl_keyfile) if args.ssl_keyfile else None,
        loop="asyncio",
        http="h11",
    )


if __name__ == "__main__":
    main()
