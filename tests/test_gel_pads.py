"""Tests for the gel pads' geometry and pixel map (Lesson 24). No simulator needed."""

import math

import pytest
import torch

from leap_xela_isaaclab.sensors.gel_pads import (
    depth_inside_capped_cylinder,
    distance_outside_capped_cylinder,
    load_gel_pads,
    read_collision_cylinders,
)
from leap_xela_isaaclab.tasks.syringe.config.leap_xela.tactile_env_cfg import POOL_SIZE, SYRINGE_MJCF_PATH

UNIT_CYLINDER = {"start": torch.tensor([0.0, 0.0, 0.0]), "end": torch.tensor([0.0, 0.0, 1.0]), "radius": 1.0}
"""Radius 1, from z = 0 to z = 1."""


@pytest.mark.parametrize(
    "point, direction, expected_depth",
    [
        ((0.9, 0.0, 0.5), (1.0, 0.0, 0.0), 0.1),  # near the side, heading out through it
        ((0.9, 0.0, 0.5), (-1.0, 0.0, 0.0), 1.9),  # the same point, heading across the whole cylinder
        ((0.0, 0.0, 0.5), (0.0, 0.0, 1.0), 0.5),  # on the axis, heading out through the top
        ((0.0, 0.0, 0.5), (0.0, 0.0, -1.0), 0.5),  # on the axis, heading out through the bottom
        ((2.0, 0.0, 0.5), (1.0, 0.0, 0.0), 0.0),  # outside: no push
        ((0.0, 0.0, 1.5), (0.0, 0.0, -1.0), 0.0),  # above the top, even if heading in
        ((0.5, 0.0, 0.5), (math.sqrt(0.5), 0.0, math.sqrt(0.5)), math.sqrt(0.5)),  # side and top at once
    ],
)
def test_depth_inside_capped_cylinder(point, direction, expected_depth):
    depth = depth_inside_capped_cylinder(
        torch.tensor([point]), torch.tensor([direction]), **UNIT_CYLINDER
    )
    assert depth.item() == pytest.approx(expected_depth, abs=1e-5)


def test_syringe_shapes_come_from_its_mjcf():
    shapes = read_collision_cylinders(SYRINGE_MJCF_PATH)
    assert [shape.body for shape in shapes] == ["housing", "housing", "housing", "shaft", "shaft"]
    barrel = shapes[1]
    assert barrel.radius == pytest.approx(0.022)


def test_pad_map_covers_every_xela_patch():
    pads = load_gel_pads()
    assert len(pads) == 18, f"expected 18 pads (4 tips, 11 finger pads, 3 palm pads), got {len(pads)}"
    for pad in pads:
        assert pad.rows % POOL_SIZE == 0 and pad.columns % POOL_SIZE == 0, f"{pad.name}: {pad.rows} x {pad.columns}"
        assert pad.valid.mean() > 0.8, f"{pad.name}: only {pad.valid.mean():.0%} of its pixels meet the pad"
        ray_lengths = (pad.ray_directions**2).sum(-1) ** 0.5
        assert abs(ray_lengths - 1.0).max() < 1e-5, f"{pad.name}: ray directions are not unit length"


@pytest.mark.parametrize(
    "point, expected_distance",
    [
        ((0.5, 0.0, 0.5), 0.0),  # inside
        ((1.5, 0.0, 0.5), 0.5),  # beside the curved side
        ((0.0, 0.0, 1.25), 0.25),  # above the top
        ((1.3, 0.0, 1.4), 0.5),  # beyond the rim: 0.3 out and 0.4 up
    ],
)
def test_distance_outside_capped_cylinder(point, expected_distance):
    distance = distance_outside_capped_cylinder(torch.tensor([point]), **UNIT_CYLINDER)
    assert distance.item() == pytest.approx(expected_distance, abs=1e-5)
