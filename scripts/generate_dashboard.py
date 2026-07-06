#!/usr/bin/env python3
"""CLI: Generate the static HTML dashboard.

Usage:
    python scripts/generate_dashboard.py
    python scripts/generate_dashboard.py --output dashboard/
    python scripts/generate_dashboard.py --months 6
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.generate import generate_dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dashboard HTML")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--months", type=int, default=3, help="Months to forecast ahead")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else None
    path = generate_dashboard(output_dir=output_dir, predict_months=args.months)

    print(f"\n📊 Dashboard ready: {path}")
