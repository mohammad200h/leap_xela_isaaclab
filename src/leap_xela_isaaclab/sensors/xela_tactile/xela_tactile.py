"""XELA fingertip tactile sensor for the LEAP-XELA hand, from Newton (MJWarp) contact data (Lesson 12).

The method is the one ROBOTIS uses for its HX5-D20 hand in Cyclo Lab (``sensors/hand_tactile``):

1. after each physics step, read every contact point of each fingertip (position, normal, force);
2. keep the points that lie on the sensor skin;
3. share each point's force among the taxels around it with a Gaussian;
4. add up, per taxel.

No new physics: the sensor only reads contacts the solver already computed.

What differs from the ROBOTIS sensor:

* **Backend.** ROBOTIS reads PhysX's contact report (``create_rigid_contact_view``). This sensor reads
  Newton's contact buffer, which ``SolverMuJoCo.update_contacts`` fills from MJWarp after every step once a
  Newton contact sensor is registered. So it runs on ``physics=newton_mjwarp``, the course's default
  backend, and not on PhysX.
* **Skin.** XELA's fingertip skin is curved, so taxels are points with their own normals (``taxels.py``),
  not cells of a flat 3x3 pad. They are the model's 24 marker sites per fingertip, not the datasheet
  layout: swap ``xela_taxels.json`` for the real one when you have it.
* **Shear.** Newton gives the full contact force vector, friction included, so the sensor also reports a
  3D force per taxel, like XELA's 3-axis taxels.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from isaaclab.sensors import SensorBase
from isaaclab.utils.math import quat_apply_inverse

from .taxels import load_taxel_map, taxel_shares
from .xela_tactile_data import XelaTactileData

if TYPE_CHECKING:
    from .xela_tactile_cfg import XelaTactileCfg


class XelaTactile(SensorBase):
    """Per-taxel contact forces on the four XELA fingertips of LEAP-XELA (Newton backend only)."""

    cfg: XelaTactileCfg

    def __init__(self, cfg: XelaTactileCfg):
        super().__init__(cfg)
        self._data = XelaTactileData()
        self._map = load_taxel_map(cfg.taxel_map_path)

    def __str__(self) -> str:
        return (
            f"XELA tactile sensor @ '{self.cfg.prim_path}':\n"
            f"\tfingertips        : {self._map.body_names}\n"
            f"\ttaxels per tip    : {self._map.num_taxels}\n"
            f"\tupdate period (s) : {self.cfg.update_period}"
        )

    @property
    def data(self) -> XelaTactileData:
        self._update_outdated_buffers()
        return self._data

    @property
    def body_names(self) -> tuple[str, ...]:
        """Fingertip bodies, in the order of the data's finger axis."""
        return self._map.body_names

    @property
    def taxel_names(self) -> tuple[str, ...]:
        """Taxels, in the order of the data's taxel axis."""
        return self._map.taxel_names

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None):
        super().reset(env_ids, env_mask)
        reset = wp.to_torch(self._resolve_indices_and_mask(env_ids, env_mask)).clone()
        self._data.taxel_normal_forces.torch[reset] = 0.0
        self._data.taxel_forces_b.torch[reset] = 0.0
        # The base class marks reset envs outdated, so the next read would refill them from the contact buffer.
        # That buffer still holds the last step of the previous episode. Keep the zeros until the next physics
        # step, when update() marks these envs outdated again.
        wp.to_torch(self._is_outdated)[reset] = False

    """
    Implementation.
    """

    def _initialize_impl(self):
        super()._initialize_impl()
        from isaaclab_newton.physics import NewtonManager

        if NewtonManager.get_model() is None:  # no Newton model: another backend (PhysX) is running
            raise RuntimeError("XelaTactile reads Newton's contact buffer: run with physics=newton_mjwarp.")

        names = "|".join(re.escape(name) for name in self._map.body_names)
        # Registering a Newton contact sensor on the fingertips is what makes the manager allocate the contact
        # force buffer and call solver.update_contacts() after every physics step. Isaac Lab's own Newton
        # ContactSensor registers the same way. We only read the shared buffer it fills.
        NewtonManager.add_contact_sensor(body_names_expr=f"{self.cfg.prim_path}/.*/({names})")

        # body index -> slot = env * F + finger, or -1 for every body that is not a fingertip.
        model = NewtonManager.get_model()
        labels = list(getattr(model, "body_label", None) or model.body_key)
        body_world = model.body_world.numpy()
        pattern = re.compile(f"{self.cfg.prim_path}/(?:.*/)?({names})")
        num_fingers = self._map.num_fingers
        body_slot = np.full(len(labels), -1, dtype=np.int64)
        for body, label in enumerate(labels):
            match = pattern.fullmatch(label)
            if match:
                body_slot[body] = body_world[body] * num_fingers + self._map.body_names.index(match.group(1))
        found = np.sort(body_slot[body_slot >= 0])
        if not np.array_equal(found, np.arange(self._num_envs * num_fingers)):
            raise RuntimeError(
                f"Expected the fingertips {self._map.body_names} once in each of {self._num_envs} envs under"
                f" '{self.cfg.prim_path}', found {len(found)} matching bodies."
            )

        self._body_slot = torch.tensor(body_slot, device=self._device)
        self._shape_body = wp.to_torch(model.shape_body).long()
        self._taxel_pos = torch.tensor(self._map.positions, device=self._device)
        self._taxel_normals = torch.tensor(self._map.normals, device=self._device)
        self._data.create_buffers(self._num_envs, num_fingers, self._map.num_taxels, self._device)

    def _fingertip_contacts(self):
        """Every contact point on a fingertip in the latest physics step, seen from the fingertip.

        Returns:
            slot (env * F + finger), body index, point in the fingertip body frame, force on the fingertip
            (world frame) and outward normal (world frame, from the fingertip towards what it touches).
        """
        from isaaclab_newton.physics import NewtonManager

        contacts = NewtonManager.get_contacts()
        if contacts is None or contacts.force is None:
            raise RuntimeError("Newton allocated no contact forces: is the active solver MJWarp?")
        count = wp.to_torch(contacts.rigid_contact_count)[:1]
        shape0 = wp.to_torch(contacts.rigid_contact_shape0).long()
        shape1 = wp.to_torch(contacts.rigid_contact_shape1).long()
        live = torch.arange(shape0.shape[0], device=self._device) < count

        def fingertip_slot(shape):
            body = torch.where(shape >= 0, self._shape_body[shape.clamp(min=0)], -1)
            slot = torch.where(live & (body >= 0), self._body_slot[body.clamp(min=0)], -1)
            return body, slot

        body0, slot0 = fingertip_slot(shape0)
        body1, slot1 = fingertip_slot(shape1)
        force = wp.to_torch(contacts.force)[:, :3]  # force on shape0, world frame
        normal = wp.to_torch(contacts.rigid_contact_normal)  # from shape0 towards shape1, world frame
        point0 = wp.to_torch(contacts.rigid_contact_point0)  # in body0's frame
        point1 = wp.to_torch(contacts.rigid_contact_point1)  # in body1's frame

        # Each contact seen from each side; a fingertip-fingertip contact counts for both fingertips.
        slot = torch.cat([slot0, slot1])
        body = torch.cat([body0, body1])
        point_b = torch.cat([point0, point1])
        force_w = torch.cat([force, -force])
        outward_w = torch.cat([normal, -normal])

        on_tip = torch.nonzero(slot >= 0).squeeze(-1)  # one device->host sync per update
        return slot[on_tip], body[on_tip], point_b[on_tip], force_w[on_tip], outward_w[on_tip]

    def _update_buffers_impl(self, env_mask: wp.array):
        from isaaclab_newton.physics import NewtonManager

        slot, body, point_b, force_w, outward_w = self._fingertip_contacts()
        body_quat = wp.to_torch(NewtonManager.get_state_0().body_q)[body, 3:7]  # (x, y, z, w)
        force_b = quat_apply_inverse(body_quat, force_w)
        outward_b = quat_apply_inverse(body_quat, outward_w)
        # The force pushes the fingertip away from what it touches, so it points against the outward normal.
        pressing = (-(force_b * outward_b).sum(-1)).clamp(min=0.0)

        finger = slot % self._map.num_fingers
        shares, _ = taxel_shares(
            point_b,
            outward_b,
            self._taxel_pos[finger],
            self._taxel_normals[finger],
            self.cfg.spread_sigma,
            self.cfg.max_distance,
            self.cfg.min_normal_alignment,
        )

        num_slots, num_taxels = self._num_envs * self._map.num_fingers, self._map.num_taxels
        normal_forces = torch.zeros(num_slots, num_taxels, device=self._device)
        normal_forces.index_add_(0, slot, shares * pressing[:, None])
        forces_b = torch.zeros(num_slots, num_taxels, 3, device=self._device)
        forces_b.index_add_(0, slot, shares[:, :, None] * force_b[:, None, :])

        shape = (self._num_envs, self._map.num_fingers, num_taxels)
        updated = wp.to_torch(env_mask)
        self._data.taxel_normal_forces.torch[updated] = normal_forces.view(shape)[updated]
        self._data.taxel_forces_b.torch[updated] = forces_b.view(*shape, 3)[updated]
