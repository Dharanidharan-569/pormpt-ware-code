"""Georeferencing positional accuracy evaluation and runtime benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from disaster_ai.georef import georeference_pixels, latlon_to_local_ned_m
from disaster_ai.models import CameraIntrinsics, UavPose


@dataclass(frozen=True, slots=True)
class GeorefEvaluationReport:
    """Summary error metrics comparing estimated positions to synthetic ground truth."""

    sample_count: int
    mean_error_m: float
    rmse_m: float
    p95_error_m: float
    max_error_m: float
    target_mean_error_m: float
    passed: bool
    elapsed_ms: float


def _pixel_for_ground_offset(
    north_m: float,
    east_m: float,
    altitude_agl_m: float,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float]:
    """Analytical nadir pixel projection for generating synthetic ground truth."""
    u = intrinsics.cx_px + (east_m / altitude_agl_m) * intrinsics.fx_px
    v = intrinsics.cy_px - (north_m / altitude_agl_m) * intrinsics.fy_px
    return u, v


def evaluate_georef_accuracy(
    *,
    num_samples: int = 200,
    gnss_sigma_m: float = 2.0,
    attitude_sigma_deg: float = 0.5,
    altitude_sigma_m: float = 1.0,
    altitude_agl_m: float = 120.0,
    target_mean_error_m: float = 10.0,
    seed: int = 42,
) -> GeorefEvaluationReport:
    """Evaluate georeferencing positional error under realistic sensor noise."""
    rng = np.random.default_rng(seed)
    intrinsics = CameraIntrinsics(
        fx_px=900.0,
        fy_px=900.0,
        cx_px=640.0,
        cy_px=480.0,
        width_px=1280,
        height_px=960,
    )
    true_lat_deg = 13.0827
    true_lon_deg = 80.2707

    # Generate ground targets within the camera footprint (+/- 35 m)
    gt_north_m = rng.uniform(-35.0, 35.0, size=num_samples)
    gt_east_m = rng.uniform(-35.0, 35.0, size=num_samples)

    errors_m = np.empty(num_samples, dtype=np.float64)
    start_s = time.perf_counter()

    for idx in range(num_samples):
        u_px, v_px = _pixel_for_ground_offset(
            float(gt_north_m[idx]),
            float(gt_east_m[idx]),
            altitude_agl_m,
            intrinsics,
        )
        # Sample noisy GNSS (radial sigma) and attitude
        gnss_n_err = rng.normal(0.0, gnss_sigma_m / np.sqrt(2.0))
        gnss_e_err = rng.normal(0.0, gnss_sigma_m / np.sqrt(2.0))
        # Shift reference pose using inverse meter offset
        noisy_lat = true_lat_deg + (gnss_n_err / 111_132.0)
        noisy_lon = true_lon_deg + (gnss_e_err / (111_320.0 * np.cos(np.deg2rad(true_lat_deg))))
        noisy_pose = UavPose(
            lat_deg=float(noisy_lat),
            lon_deg=float(noisy_lon),
            altitude_agl_m=float(altitude_agl_m + rng.normal(0.0, altitude_sigma_m)),
            yaw_deg=float(rng.normal(0.0, attitude_sigma_deg)),
            pitch_deg=float(rng.normal(0.0, attitude_sigma_deg)),
            roll_deg=float(rng.normal(0.0, attitude_sigma_deg)),
            gimbal_pitch_deg=-90.0,
            gnss_sigma_m=gnss_sigma_m,
            attitude_sigma_deg=attitude_sigma_deg,
            altitude_sigma_m=altitude_sigma_m,
        )
        res = georeference_pixels([(u_px, v_px)], noisy_pose, intrinsics)
        est_n, est_e = latlon_to_local_ned_m(
            float(res.lat_deg[0]), float(res.lon_deg[0]), true_lat_deg, true_lon_deg
        )
        errors_m[idx] = float(np.hypot(est_n - gt_north_m[idx], est_e - gt_east_m[idx]))

    elapsed_ms = (time.perf_counter() - start_s) * 1000.0
    mean_err = float(np.mean(errors_m))
    return GeorefEvaluationReport(
        sample_count=num_samples,
        mean_error_m=mean_err,
        rmse_m=float(np.sqrt(np.mean(errors_m**2))),
        p95_error_m=float(np.percentile(errors_m, 95)),
        max_error_m=float(np.max(errors_m)),
        target_mean_error_m=target_mean_error_m,
        passed=mean_err <= target_mean_error_m,
        elapsed_ms=elapsed_ms,
    )


def benchmark_vectorized_georef(batch_size: int = 1000) -> float:
    """Measure vectorized batch georeferencing runtime in milliseconds."""
    rng = np.random.default_rng(7)
    pixels = rng.uniform([100.0, 100.0], [1180.0, 860.0], size=(batch_size, 2))
    intrinsics = CameraIntrinsics(
        fx_px=900.0, fy_px=900.0, cx_px=640.0, cy_px=480.0, width_px=1280, height_px=960
    )
    pose = UavPose(lat_deg=13.0827, lon_deg=80.2707, altitude_agl_m=120.0, gimbal_pitch_deg=-90.0)
    t0 = time.perf_counter()
    georeference_pixels(pixels, pose, intrinsics)
    return (time.perf_counter() - t0) * 1000.0
