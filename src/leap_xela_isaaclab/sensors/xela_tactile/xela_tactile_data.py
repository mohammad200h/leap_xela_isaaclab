"""Data container of the XELA fingertip tactile sensor (Lesson 12)."""

from __future__ import annotations

import warp as wp

from isaaclab.utils.warp import ProxyArray


class XelaTactileData:
    """Taxel forces, in the order of the taxel map: fingers ``th, if, mf, rf``, 24 taxels each."""

    def __init__(self):
        self._taxel_normal_forces: ProxyArray | None = None
        self._taxel_forces_b: ProxyArray | None = None

    @property
    def taxel_normal_forces(self) -> ProxyArray | None:
        """Force pressing into each taxel along the contact normal [N]. Never negative.

        Shape is (num_envs, F, T), dtype wp.float32. This is what a pressure-only sensor would read.
        """
        return self._taxel_normal_forces

    @property
    def taxel_forces_b(self) -> ProxyArray | None:
        """Contact force on each taxel, as a 3D vector in the fingertip body frame [N].

        Shape is (num_envs, F, T, 3), dtype wp.float32. It includes the friction (shear) part, which XELA's
        3-axis taxels also measure. Its component along a taxel's inward normal is the pressing force.
        """
        return self._taxel_forces_b

    def create_buffers(self, num_envs: int, num_fingers: int, num_taxels: int, device: str) -> None:
        self._taxel_normal_forces = ProxyArray(wp.zeros((num_envs, num_fingers, num_taxels), dtype=wp.float32, device=device))
        self._taxel_forces_b = ProxyArray(
            wp.zeros((num_envs, num_fingers, num_taxels, 3), dtype=wp.float32, device=device)
        )
