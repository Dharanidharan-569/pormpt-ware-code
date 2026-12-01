"""CLI evaluation script verifying georeferencing positional error <= 10 m."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from disaster_ai.evaluation import benchmark_vectorized_georef, evaluate_georef_accuracy


def main() -> int:
    """Run synthetic georeferencing accuracy test and vectorized batch benchmark."""
    report = evaluate_georef_accuracy(
        num_samples=250,
        gnss_sigma_m=2.0,
        attitude_sigma_deg=0.5,
        altitude_sigma_m=1.0,
        target_mean_error_m=10.0,
    )
    batch_ms = benchmark_vectorized_georef(batch_size=1000)
    status = "PASS" if report.passed else "FAIL"
    summary = {
        "status": status,
        "samples": report.sample_count,
        "mean_error_m": round(report.mean_error_m, 3),
        "rmse_m": round(report.rmse_m, 3),
        "p95_error_m": round(report.p95_error_m, 3),
        "max_error_m": round(report.max_error_m, 3),
        "target_mean_error_m": report.target_mean_error_m,
        "eval_elapsed_ms": round(report.elapsed_ms, 2),
        "vectorized_1000px_ms": round(batch_ms, 2),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
