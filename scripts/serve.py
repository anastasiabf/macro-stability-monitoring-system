#!/usr/bin/env python3
"""Start FastAPI server with interactive dashboard + API.

Port is read from .env (DASHBOARD_SERVER_PORT) by default.
Usage:
    python scripts/serve.py                  # use port from .env
    python scripts/serve.py --port 8080      # override
    python scripts/serve.py --reload          # dev mode
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Macro Stability Monitoring server")
    parser.add_argument("--port", type=int, default=None,
                        help=f"Server port (default from .env: {settings.DASHBOARD_SERVER_PORT})")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    port = args.port or settings.API_SERVER_PORT

    import uvicorn

    print(f"""
╔══════════════════════════════════════════════════════╗
║  📊 Macro Stability Monitoring — API Server         ║
║                                                      ║
║  API Docs:   http://{args.host}:{port}/docs              ║
║  Predict:    POST /api/predict                       ║
║  Health:     GET  /api/health                        ║
║                                                      ║
║  Port from .env: API_SERVER_PORT={port}                 ║
╚══════════════════════════════════════════════════════╝
""")

    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=port,
        reload=args.reload,
        log_level="info",
    )
