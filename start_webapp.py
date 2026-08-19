#!/usr/bin/env python3
"""Serve the interactive explainer and open it in a local browser."""

from __future__ import annotations

import argparse
import functools
import http.server
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Optional, Tuple


PROJECT_DIR = Path(__file__).resolve().parent
WEBAPP_DIR = PROJECT_DIR / "webapp"


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    """Serve the app without letting Chrome reuse stale development assets."""

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format_string: str, *args: object) -> None:
        print(f"[webapp] {format_string % args}")


def create_server(preferred_port: int) -> Tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(NoCacheHandler, directory=str(WEBAPP_DIR))
    last_error: Optional[OSError] = None
    for port in range(preferred_port, preferred_port + 20):
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
            return server, port
        except OSError as error:
            last_error = error
    raise RuntimeError(
        f"Could not find a free port from {preferred_port} to {preferred_port + 19}"
    ) from last_error


def open_browser(url: str, chrome: bool) -> None:
    if chrome and sys.platform == "darwin":
        try:
            subprocess.Popen(
                ["open", "-a", "Google Chrome", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve webapp/ locally and open the Fourier Embedding Lab."
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-browser", action="store_true", help="serve without opening a browser"
    )
    parser.add_argument(
        "--default-browser",
        action="store_true",
        help="use the system default instead of explicitly requesting Chrome on macOS",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not WEBAPP_DIR.joinpath("index.html").is_file():
        raise SystemExit(f"Web app not found at {WEBAPP_DIR}")
    if not 1 <= args.port <= 65516:
        raise SystemExit("--port must be between 1 and 65516")

    server, port = create_server(args.port)
    url = f"http://127.0.0.1:{port}/"
    print("\nFourier Embedding Lab is ready:")
    print(f"  {url}")
    print("\nKeep this terminal open. Press Control-C to stop the app.\n")
    if not args.no_browser:
        timer = threading.Timer(
            0.35, open_browser, args=(url, not args.default_browser)
        )
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web app.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
