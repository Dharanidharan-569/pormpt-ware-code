"""Vectorized UAV camera-to-WGS84 georeferencing and 1-sigma error propagation.

Coordinate conventions:
- Camera frame (OpenCV): +x right, +y down, +z optical axis forward.
- UAV Body frame (aerospace): +X nose/forward, +Y starboard/right, +Z down.
- Local Tangent Frame (NED): +N North, +E East, +D Down.
- Euler rotations use intrinsic ZYX order: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
- Gimbal pitch = -90 deg points the camera nadir (+z_cam aligned with +Z_body).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from pyproj import CRS, Proj, Transformer

from disaster_ai.errors import GeorefError
from disaster_ai.models import CameraIntrinsics, UavPose

_WGS84_CRS = CRS.from_epsg(4326)
_MIN_DOWN_COMPONENT = 1e-4
_FINITE_DIFF_EPS_DEG = 1e-3
_FINITE_DIFF_EPS_M = 1e-2


@dataclass(frozen=True, slots=True)
class GeorefBatchResult:
    """Vectorized georeferencing outputs for N pixel coordinates."""

    lat_deg: NDArray[np.float64]
    lon_deg: NDArray[np.float64]
    north_m: NDArray[np.float64]
    east_m: NDArray[np.float64]
    uncertainty_m: NDArray[np.float64]


def _rot_x(angle_rad: float) -> NDArray[np.float64]:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(angle_rad: float) -> NDArray[np.float64]:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle_rad: float) -> NDArray[np.float64]:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _euler_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> NDArray[np.float64]:
    """Build ZYX intrinsic rotation matrix from degrees."""
    rz = _rot_z(np.deg2rad(yaw_deg))
    ry = _rot_y(np.deg2rad(pitch_deg))
    rx = _rot_x(np.deg2rad(roll_deg))
    return rz @ ry @ rx


def _camera_to_ned_matrix(pose: UavPose) -> NDArray[np.float64]:
    """Compute 3x3 rotation matrix from OpenCV camera frame to local NED frame."""
    # Map OpenCV camera (+x right, +y down, +z fwd) to forward-facing body (+X fwd, +Y right, +Z dn)
    r_mount = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    r_gimbal = _euler_zyx(pose.gimbal_yaw_deg, pose.gimbal_pitch_deg, pose.gimbal_roll_deg)
    r_uav = _euler_zyx(pose.yaw_deg, pose.pitch_deg, pose.roll_deg)
    return r_uav @ r_gimbal @ r_mount


def _undistort_to_camera_rays(
    pixels_uv: NDArray[np.float64],
    intrinsics: CameraIntrinsics,
) -> NDArray[np.float64]:
    """Undistort Nx2 pixel array into Nx3 homogeneous camera rays [x, y, 1]."""
    pts = pixels_uv.reshape(-1, 1, 2).astype(np.float64)
    k_mat = np.array(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.array(
        [intrinsics.k1, intrinsics.k2, intrinsics.p1, intrinsics.p2, 0.0],
        dtype=np.float64,
    )
    undistorted = cv2.undistortPoints(pts, k_mat, dist).reshape(-1, 2)
    ones = np.ones((undistorted.shape[0], 1), dtype=np.float64)
    return np.hstack([undistorted, ones])


def _intersect_ground_ned(
    cam_rays: NDArray[np.float64],
    pose: UavPose,
    terrain_elevation_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project camera rays into local NED ground plane offsets (north_m, east_m)."""
    height_above_ground_m = pose.altitude_agl_m - terrain_elevation_m
    if height_above_ground_m <= 0.0:
        raise GeorefError(
            f"UAV altitude ({pose.altitude_agl_m} m) must exceed terrain ({terrain_elevation_m} m)"
        )
    r_cam_to_ned = _camera_to_ned_matrix(pose)
    ned_rays = cam_rays @ r_cam_to_ned.T
    down = ned_rays[:, 2]
    if np.any(down <= _MIN_DOWN_COMPONENT):
        raise GeorefError("One or more image rays point at or above the horizon (down <= 0)")
    scale = height_above_ground_m / down
    north_m = scale * ned_rays[:, 0]
    east_m = scale * ned_rays[:, 1]
    return north_m, east_m


def _propagate_uncertainty_m(
    cam_rays: NDArray[np.float64],
    pose: UavPose,
    terrain_elevation_m: float,
    base_north_m: NDArray[np.float64],
    base_east_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute first-order 1-sigma horizontal positional uncertainty in metres."""
    # Start with horizontal GNSS variance (radial sigma split equally across N and E)
    var_n = np.full_like(base_north_m, 0.5 * (pose.gnss_sigma_m**2))
    var_e = np.full_like(base_east_m, 0.5 * (pose.gnss_sigma_m**2))

    perturbations: list[tuple[str, float, float]] = [
        ("yaw_deg", _FINITE_DIFF_EPS_DEG, pose.attitude_sigma_deg),
        ("pitch_deg", _FINITE_DIFF_EPS_DEG, pose.attitude_sigma_deg),
        ("roll_deg", _FINITE_DIFF_EPS_DEG, pose.attitude_sigma_deg),
        ("altitude_agl_m", _FINITE_DIFF_EPS_M, pose.altitude_sigma_m),
    ]
    for field_name, eps, sigma in perturbations:
        if sigma <= 0.0:
            continue
        perturbed_pose = pose.model_copy(update={field_name: getattr(pose, field_name) + eps})
        p_n, p_e = _intersect_ground_ned(cam_rays, perturbed_pose, terrain_elevation_m)
        dn = (p_n - base_north_m) / eps
        de = (p_e - base_east_m) / eps
        var_n += (dn * sigma) ** 2
        var_e += (de * sigma) ** 2

    return np.sqrt(var_n + var_e)


def _aeqd_transformer(lat_deg: float, lon_deg: float, *, inverse: bool = False) -> Transformer:
    """Create Azimuthal Equidistant <-> WGS84 pyproj transformer centred on UAV GNSS."""
    local_crs = Proj(proj="aeqd", lat_0=lat_deg, lon_0=lon_deg, datum="WGS84", units="m").crs
    if inverse:
        return Transformer.from_crs(_WGS84_CRS, local_crs, always_xy=True)
    return Transformer.from_crs(local_crs, _WGS84_CRS, always_xy=True)


def georeference_pixels(
    pixels_uv: NDArray[np.float64] | list[tuple[float, float]],
    pose: UavPose,
    intrinsics: CameraIntrinsics,
    terrain_elevation_m: float = 0.0,
) -> GeorefBatchResult:
    """Georeference N pixel points in one vectorized batch to WGS84 lat/lon."""
    pts = np.asarray(pixels_uv, dtype=np.float64)
    if pts.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return GeorefBatchResult(empty, empty, empty, empty, empty)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise GeorefError("pixels_uv must have shape (N, 2)")
    if not np.all(np.isfinite(pts)):
        raise GeorefError("pixels_uv contains non-finite values")

    cam_rays = _undistort_to_camera_rays(pts, intrinsics)
    north_m, east_m = _intersect_ground_ned(cam_rays, pose, terrain_elevation_m)
    uncertainty_m = _propagate_uncertainty_m(cam_rays, pose, terrain_elevation_m, north_m, east_m)

    transformer = _aeqd_transformer(pose.lat_deg, pose.lon_deg, inverse=False)
    lon_arr, lat_arr = transformer.transform(east_m, north_m)
    return GeorefBatchResult(
        lat_deg=np.asarray(lat_arr, dtype=np.float64),
        lon_deg=np.asarray(lon_arr, dtype=np.float64),
        north_m=north_m,
        east_m=east_m,
        uncertainty_m=uncertainty_m,
    )


def latlon_to_local_ned_m(
    lat_deg: float,
    lon_deg: float,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> tuple[float, float]:
    """Convert WGS84 lat/lon to local (north_m, east_m) relative to reference GNSS."""
    transformer = _aeqd_transformer(ref_lat_deg, ref_lon_deg, inverse=True)
    east_m, north_m = transformer.transform(lon_deg, lat_deg)
    return float(north_m), float(east_m)
