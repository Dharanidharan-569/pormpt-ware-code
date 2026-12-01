"""Unit tests for multi-temporal before/after change detection and damage grading."""

from __future__ import annotations

import numpy as np

from disaster_ai.config import Settings
from disaster_ai.damage import assess_multitemporal_damage, compute_change_map, grade_damage_index
from disaster_ai.demo_data import build_synthetic_scene
from disaster_ai.models import DamageGrade


def test_damage_grading_boundaries(test_settings: Settings) -> None:
    """Verify threshold mapping across all DamageGrade levels."""
    assert grade_damage_index(0.05, test_settings) == DamageGrade.NONE
    assert grade_damage_index(0.20, test_settings) == DamageGrade.MINOR
    assert grade_damage_index(0.45, test_settings) == DamageGrade.MAJOR
    assert grade_damage_index(0.75, test_settings) == DamageGrade.DESTROYED


def test_change_map_optical_and_sar(test_settings: Settings) -> None:
    """Fused optical + SAR change map detects flooded sector damage."""
    scene = build_synthetic_scene(seed=10, num_frames=1)
    no_sar = compute_change_map(scene.satellite.before_rgb, scene.satellite.after_rgb, None)
    with_sar = compute_change_map(
        scene.satellite.before_rgb, scene.satellite.after_rgb, scene.satellite.sar_change_map
    )
    assert no_sar.shape == (256, 256)
    assert float(np.max(with_sar)) > float(np.mean(with_sar))

    assessments, _ = assess_multitemporal_damage(
        scene.satellite, [], scene.road_edges, test_settings
    )
    assert len(assessments) == 3
    flood_zone = next(a for a in assessments if a.zone_id == "ZONE_B_FLOOD")
    assert flood_zone.overall_grade in {DamageGrade.MAJOR, DamageGrade.DESTROYED}
