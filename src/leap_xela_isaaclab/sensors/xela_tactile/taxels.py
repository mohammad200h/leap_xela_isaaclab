"""The XELA taxel map and the rule that shares a contact's force among taxels (Lesson 12).

Same idea as ROBOTIS' HX5-D20 fingertip sensor in Cyclo Lab (``fingertip_pads.py``), with two changes for
the XELA skin. The skin is curved, so the taxels are points on the surface, each with its own outward
normal, instead of a flat 3x3 grid. And a contact belongs to the skin when it lies close to a taxel, not
when it projects onto a flat pad.

The taxel centres are the 24 marker sites of the LEAP-XELA model (a centre line and two arcs per
fingertip), not the real sensor's layout. Each one stands for the patch of skin nearest to it. To use the
real layout, write its centres into ``xela_taxels.json``; nothing else changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from leap_xela_isaaclab.assets import LEAP_XELA_ISAACLAB_ASSETS_DIR

TAXEL_MAP_PATH = LEAP_XELA_ISAACLAB_ASSETS_DIR / "xela_taxels.json"
"""Written by ``scripts/assets/make_taxel_map.py``."""


@dataclass(frozen=True)
class TaxelMap:
    body_names: tuple[str, ...]
    """Fingertip bodies, in the order the sensor reports them."""
    taxel_names: tuple[str, ...]
    """Taxels of one fingertip, in the order the sensor reports them."""
    positions: np.ndarray
    """Taxel centres in their fingertip body frame [m]. Shape is (F, T, 3)."""
    normals: np.ndarray
    """Outward unit normals in their fingertip body frame. Shape is (F, T, 3)."""

    @property
    def num_fingers(self) -> int:
        return len(self.body_names)

    @property
    def num_taxels(self) -> int:
        return len(self.taxel_names)


def load_taxel_map(path: str | Path = TAXEL_MAP_PATH) -> TaxelMap:
    data = json.loads(Path(path).read_text())
    return TaxelMap(
        body_names=tuple(data["body_names"]),
        taxel_names=tuple(data["taxel_names"]),
        positions=np.asarray(data["positions"], dtype=np.float32),
        normals=np.asarray(data["normals"], dtype=np.float32),
    )


def taxel_shares(
    points: torch.Tensor,
    contact_normals: torch.Tensor,
    taxel_pos: torch.Tensor,
    taxel_normals: torch.Tensor,
    sigma: float,
    max_distance: float,
    min_alignment: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Share of each contact's force that each taxel of its fingertip takes.

    Args:
        points: Contact points in the fingertip body frame [m]. Shape is (M, 3).
        contact_normals: Outward contact normals (from the fingertip towards what it touches), body frame. (M, 3).
        taxel_pos: Taxel centres of each contact's fingertip, body frame [m]. Shape is (M, T, 3).
        taxel_normals: Outward taxel normals of each contact's fingertip, body frame. Shape is (M, T, 3).
        sigma: Standard deviation of the Gaussian that spreads a contact over nearby taxels [m]. 0 gives
            the whole contact to the nearest taxel.
        max_distance: A contact farther than this from every taxel is not on the skin [m].
        min_alignment: Smallest cosine between the contact normal and the nearest taxel's normal.

    Returns:
        The shares, shape (M, T), which add up to 1 for a kept contact and to 0 for a dropped one, and the
        kept mask, shape (M,).
    """
    d2 = ((points[:, None, :] - taxel_pos) ** 2).sum(-1)  # (M, T)
    d2_min, nearest = d2.min(dim=1)
    nearest_normal = taxel_normals[torch.arange(len(points), device=points.device), nearest]
    alignment = (contact_normals * nearest_normal).sum(-1)
    kept = (d2_min <= max_distance**2) & (alignment >= min_alignment)

    if sigma > 0.0:
        # Measured from the nearest taxel, so a narrow Gaussian still leaves that taxel its share.
        shares = torch.exp(-(d2 - d2_min[:, None]) / (2.0 * sigma**2))
        shares = shares / shares.sum(dim=1, keepdim=True)
    else:
        shares = torch.nn.functional.one_hot(nearest, d2.shape[1]).to(points.dtype)
    return shares * kept[:, None], kept
