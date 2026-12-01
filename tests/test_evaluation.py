"""Evaluation test verifying georeferencing positional error <= 10 m."""

from __future__ import annotations

from disaster_ai.evaluation import benchmark_vectorized_georef, evaluate_georef_accuracy


def test_georef_accuracy_within_10m_target() -> None:
    """Mean positional error on synthetic ground truth with GNSS 2 m, att 0.5 deg is <= 10 m."""
    report = evaluate_georef_accuracy(
        num_samples=150,
        gnss_sigma_m=2.0,
        attitude_sigma_deg=0.5,
        altitude_sigma_m=1.0,
        target_mean_error_m=10.0,
        seed=42,
    )
    assert report.passed is True
    assert report.mean_error_m <= 10.0
    assert report.p95_error_m <= 15.0
    assert benchmark_vectorized_georef(250) < 1000.0
