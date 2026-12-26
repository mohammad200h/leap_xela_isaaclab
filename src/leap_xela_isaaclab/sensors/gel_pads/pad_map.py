"""The pixel layout of the simulated camera-based tactile pads, as written by ``scripts/assets/make_gel_pad_map.py``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leap_xela_isaaclab.assets import LEAP_XELA_ISAACLAB_ASSETS_DIR

GEL_PAD_MAP_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "gel_pads.json"


@dataclass(frozen=True)
class GelPad:
    """One pad: a grid of pixels on the hand's surface, each looking into the hand along its own ray."""

    name: str
    """For example "if_tip" or "palm_bottom"."""
    body: str
    """The hand link the pad is fixed to."""
    rows: int
    columns: int
    pixel_pitch: float
    """Distance between neighbouring pixels along a row [m]."""
    ray_directions: np.ndarray
    """Direction in which each pixel measures: into the hand, towards the pad's camera. Unit length, link frame,
    shape (rows, columns, 3). All the same on a flat pad; fanned out on a fingertip."""
    surface_points: np.ndarray
    """Where each pixel meets the undeformed pad surface, link frame [m], shape (rows, columns, 3)."""
    valid: np.ndarray
    """False for pixels whose ray missed the pad (past a fingertip's curved edge), shape (rows, columns)."""

    @property
    def num_pixels(self) -> int:
        return self.rows * self.columns


def load_gel_pads(path: str | Path = GEL_PAD_MAP_PATH) -> tuple[GelPad, ...]:
    """Read every pad from the JSON, in the order the sensor reports them."""
    data = json.loads(Path(path).read_text())
    return tuple(
        GelPad(
            name=pad["name"],
            body=pad["body"],
            rows=pad["rows"],
            columns=pad["columns"],
            pixel_pitch=pad["pixel_pitch"],
            ray_directions=np.asarray(pad["ray_directions"], dtype=np.float32),
            surface_points=np.asarray(pad["surface_points"], dtype=np.float32),
            valid=np.asarray(pad["valid"], dtype=bool),
        )
        for pad in data["pads"]
    )
