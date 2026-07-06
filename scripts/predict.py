#!/usr/bin/env python3
"""CLI: Predict inflation for a target month.

Usage:
    python scripts/predict.py --month 2024-06
    python scripts/predict.py --from 2024-03 --to 2024-06
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.pipeline.prediction_pipeline import PredictionPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict inflation")
    parser.add_argument("--month", type=str, help="Target month (YYYY-MM)")
    parser.add_argument("--from", dest="from_month", type=str, help="Start month (YYYY-MM)")
    parser.add_argument("--to", dest="to_month", type=str, help="End month (YYYY-MM)")
    args = parser.parse_args()

    pipeline = PredictionPipeline()
    pipeline.load()

    if args.month:
        result = pipeline.predict(args.month)
        pct = result.get('predicted_inflasi_pct', result.get('predicted_inflasi_normalized', 0))
        ci_lo = result.get('ci_lower_pct', result.get('ci_lower', 0))
        ci_hi = result.get('ci_upper_pct', result.get('ci_upper', 0))
        print(f"\n  Prediksi Inflasi — {result['target_month']}")
        print(f"  {'─' * 35}")
        print(f"  Prediksi : {pct:.2f}%")
        print(f"  95% CI   : [{ci_lo:.2f}%, {ci_hi:.2f}%]")
        print()

    elif args.from_month and args.to_month:
        df = pipeline.predict_range(args.from_month, args.to_month)
        print(df.to_string())
        print()

    else:
        # Default: predict next month
        last_month = pipeline.feature_matrix["year_month"].max()
        next_month = last_month + 1
        result = pipeline.predict(next_month)
        pct = result.get('predicted_inflasi_pct', result.get('predicted_inflasi_normalized', 0))
        ci_lo = result.get('ci_lower_pct', result.get('ci_lower', 0))
        ci_hi = result.get('ci_upper_pct', result.get('ci_upper', 0))
        print(f"\n  Prediksi Inflasi — {result['target_month']}")
        print(f"  {'─' * 35}")
        print(f"  Prediksi : {pct:.2f}%")
        print(f"  95% CI   : [{ci_lo:.2f}%, {ci_hi:.2f}%]")
        print()
