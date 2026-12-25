"""Lightweight local HTTP static server for external-bundle HTML viewers."""
from __future__ import annotations

import functools
import http.server
import socket
from pathlib import Path


def pick_unused_port(preferred: int = 0) -> int:
    """Pick an unused high port on 127.0.0.1 (never colliding with 5173/8000)."""
    if preferred and preferred not in (5173, 5174, 8000, 8001):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", preferred))
                return preferred
            except OSError:
                pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def serve_directory(directory: str | Path, *, port: int = 0, host: str = "127.0.0.1") -> None:
    """Serve a viz external-mode output directory over HTTP until Ctrl-C."""
    root = Path(directory).expanduser().resolve()
    if root.is_file():
        root = root.parent
    if not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    actual_port = pick_unused_port(port)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    with http.server.ThreadingHTTPServer((host, actual_port), handler) as httpd:
        print(f"Serving {root} at http://{host}:{actual_port}/index.html", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
