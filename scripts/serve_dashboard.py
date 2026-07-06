#!/usr/bin/env python3
"""Serve the static dashboard HTML on DASHBOARD_SERVER_PORT from .env.

Usage:
    python scripts/serve_dashboard.py
    python scripts/serve_dashboard.py --port 9000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler
import socket

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings


class CORSRequestHandler(SimpleHTTPRequestHandler):
    """Add CORS headers so the dashboard can call the API on a different port."""

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def log_message(self, format, *args):
        print(f"[dashboard] {args[0]}")


def find_free_port(start: int) -> int:
    """Find a free port starting from `start`."""
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dashboard static server")
    parser.add_argument("--port", type=int, default=None,
                        help=f"Port (default from .env: {settings.DASHBOARD_SERVER_PORT})")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    port = args.port or settings.DASHBOARD_SERVER_PORT

    # Try to use the configured port, fall back to next available
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
    except OSError:
        port = find_free_port(port + 1)

    dashboard_dir = PROJECT_ROOT / "dashboard"
    if not dashboard_dir.exists():
        print("Error: dashboard/ directory not found. Run generate_dashboard.py first.")
        sys.exit(1)

    import os
    os.chdir(str(dashboard_dir))

    server = HTTPServer((args.host, port), CORSRequestHandler)

    print(f"""
╔══════════════════════════════════════════════════════╗
║  📊 Dashboard Static Server                         ║
║                                                      ║
║  Dashboard:  http://{args.host}:{port}                  ║
║  API calls:  http://localhost:{settings.API_SERVER_PORT}                ║
║                                                      ║
║  Port from .env: DASHBOARD_SERVER_PORT={settings.DASHBOARD_SERVER_PORT}          ║
╚══════════════════════════════════════════════════════╝
""")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down…")
        server.shutdown()
