"""Start the browser reader and its API on one private loopback socket."""

from __future__ import annotations

import argparse
import socket
import sys
import webbrowser
from collections.abc import Callable


def serve(*, port: int = 0, on_ready: Callable[[str], None]) -> None:
    import uvicorn

    from core.config import CHROMA_DB_DIR, PROCESSED_DIR
    from knowledge_base.transactions import application_lock
    from web_api.app import STATIC, create_app
    from web_api.runtime import Runtime

    if not (STATIC / "index.html").is_file():
        raise RuntimeError("缺少网页文件，请先执行 npm --prefix web ci 和 npm --prefix web run build。")
    with application_lock(PROCESSED_DIR, CHROMA_DB_DIR), socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))
        port = sock.getsockname()[1]
        runtime = Runtime()

        def shutdown():
            server.should_exit = True

        class LocalServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                if not self.should_exit:
                    on_ready(f"http://127.0.0.1:{port}/#code={runtime.invite()}")

        app = create_app(port, runtime=runtime, shutdown=shutdown)
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            access_log=False,
            proxy_headers=False,
            log_level="warning",
            ws="none",
            server_header=False,
            timeout_keep_alive=4,
        )
        server = LocalServer(config)
        server.run(sockets=[sock])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在本机浏览器中打开 StoryRag。")
    parser.add_argument("--port", type=int, default=0, help="默认自动分配空闲端口")
    parser.add_argument("--no-open", action="store_true", help="仅在当前终端显示一次性启动链接")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("端口应在 0 至 65535 之间。")

    def launch(url: str) -> None:
        print("StoryRag 已启动。可在网页退出服务，或在本窗口按 Ctrl+C。", flush=True)
        if args.no_open or not webbrowser.open(url):
            print("本机一次性启动链接（5 分钟内有效，请勿分享）", flush=True)
            print(url, flush=True)

    try:
        serve(port=args.port, on_ready=launch)
    except ModuleNotFoundError as exc:
        print(f'缺少依赖 {exc.name}，请运行 python -m pip install -e ".[web]"', file=sys.stderr)
        return 1
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
