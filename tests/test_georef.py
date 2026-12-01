"""Unit tests for vectorized UAV georeferencing and error propagation."""

from __future__ import annotations

import numpy as np
import pytest

from disaster_ai.errors import GeorefError
from disaster_ai.georef import georeference_pixels, latlon_to_local_ned_m
from disaster_ai.models import CameraIntrinsics, UavPose


def _default_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        fx_px=500.0,
        fy_px=500.0,
        cx_px=320.0,
        cy_px=240.0,
        width_px=640,
        height_px=480,
    )


def test_nadir_center_and_known_offsets() -> None:
    """Nadir camera at 100 m maps center to UAV GNSS and off-center pixels analytically."""
    intrinsics = _default_intrinsics()
    pose = UavPose(
        lat_deg=13.0827,
        lon_deg=80.2707,
        altitude_agl_m=100.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        gimbal_pitch_deg=-90.0,
        gnss_sigma_m=2.0,
        attitude_sigma_deg=0.0,
        altitude_sigma_m=0.0,
    )
    # Center, +100 px right (+20 m East), -100 px up (+20 m North)
    pixels = [(320.0, 240.0), (420.0, 240.0), (320.0, 140.0)]
    res = georeference_pixels(pixels, pose, intrinsics)

    assert res.north_m[0] == pytest.approx(0.0, abs=1e-6)
    assert res.east_m[0] == pytest.approx(0.0, abs=1e-6)
    assert res.east_m[1] == pytest.approx(20.0, abs=1e-5)
    assert res.north_m[1] == pytest.approx(0.0, abs=1e-5)
    assert res.north_m[2] == pytest.approx(20.0, abs=1e-5)
    assert res.east_m[2] == pytest.approx(0.0, abs=1e-5)
    assert res.uncertainty_m[0] == pytest.approx(2.0, abs=1e-3)

    # Round-trip lat/lon -> local NED
    n_rt, e_rt = latlon_to_local_ned_m(
        float(res.lat_deg[2]), float(res.lon_deg[2]), pose.lat_deg, pose.lon_deg
    )
    assert n_rt == pytest.approx(20.0, abs=0.05)
    assert e_rt == pytest.approx(0.0, abs=0.05)


def test_yaw_rotation_90_deg() -> None:
    """With yaw=+90 deg (nose East), image-top pixel maps +20 m East."""
    intrinsics = _default_intrinsics()
    pose = UavPose(
        lat_deg=13.0827,
        lon_deg=80.2707,
        altitude_agl_m=100.0,
        yaw_deg=90.0,
        gimbal_pitch_deg=-90.0,
    )
    res = georeference_pixels([(320.0, 140.0)], pose, intrinsics)
    assert res.east_m[0] == pytest.approx(20.0, abs=1e-4)
    assert res.north_m[0] == pytest.approx(0.0, abs=1e-4)


def test_above_horizon_raises_georef_error() -> None:
    """Rays pointing at or above the horizon must raise GeorefError."""
    intrinsics = _default_intrinsics()
    pose = UavPose(
        lat_deg=13.0827,
        lon_deg=80.2707,
        altitude_agl_m=100.0,
        gimbal_pitch_deg=15.0,
    )
    with pytest.raises(GeorefError):
        georeference_pixels([(320.0, 240.0)], pose, intrinsics)


def test_empty_and_invalid_inputs() -> None:
    """Empty input returns empty arrays; bad shape or NaN raises GeorefError."""
    intrinsics = _default_intrinsics()
    pose = UavPose(lat_deg=13.0827, lon_deg=80.2707, altitude_agl_m=100.0)
    empty_res = georeference_pixels([], pose, intrinsics)
    assert empty_res.lat_deg.size == 0

    with pytest.raises(GeorefError):
        georeference_pixels(np.array([1.0, 2.0]), pose, intrinsics)  # 1D

    with pytest.raises(GeorefError):
        georeference_pixels(np.array([[np.nan, 240.0]]), pose, intrinsics)


def test_uncertainty_grows_with_attitude_sigma() -> None:
    """Higher attitude sigma produces larger propagated 1-sigma positional uncertainty."""
    intrinsics = _default_intrinsics()
    low_sig = UavPose(
        lat_deg=13.0827, lon_deg=80.2707, altitude_agl_m=120.0, attitude_sigma_deg=0.2
    )
    high_sig = low_sig.model_copy(update={"attitude_sigma_deg": 2.0})
    r_low = georeference_pixels([(420.0, 340.0)], low_sig, intrinsics)
    r_high = georeference_pixels([(420.0, 340.0)], high_sig, intrinsics)
    assert r_high.uncertainty_m[0] > r_low.uncertainty_m[0]
