# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

LEAP_XELA_MUJOCO_ASSET_DIR = Path(__file__).resolve().parents[3] / "leapXELA_model"
"""Path to the LEAP-XELA MuJoCo (MJCF) model sources at the repository root."""

LEAP_XELA_ISAACLAB_ASSETS_DIR = Path(__file__).resolve().parent / "data"
"""Path to project-owned asset data."""
