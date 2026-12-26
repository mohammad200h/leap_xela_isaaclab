"""Observation term: the deformation maps of all of the hand's gel pads.

Each control step:

1. move every pad pixel's point and ray from its link's frame into the world, using the links' current poses;
2. move them on into the frame of each body of the touched object;
3. for every pixel, ask how far the object has pushed past the undeformed pad along the ray (geometry.py), plus
   the gel layer's compression if there is one (``gel_layer``);
4. keep the deepest answer over the object's shapes, and clip it at the gel's thickness;
5. optionally shrink each pad's image by max-pooling, and squash the depths into 0 to 1.

It reads only the bodies' poses, not the physics engine's contact list, so it works on any backend and adds no
copies from the GPU to the CPU. The price is that it only feels the one object it is given (the syringe); a finger
pressing on another finger or on the palm reads nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .geometry import CappedCylinder, depth_inside_capped_cylinder, distance_outside_capped_cylinder
from .pad_map import GEL_PAD_MAP_PATH, GelPad, load_gel_pads

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg

METRES_TO_MILLIMETRES = 1000.0


class GelPadDeformation(ManagerTermBase):
    """How far the object has pushed each pixel of each pad, shape (num_envs, total pixels after pooling).

    The pads follow one another in the order of the pad map (fingertips, finger links, palm), each one row by
    row. ``images()`` cuts the latest full-resolution result back into one image per pad.

    Parameters (``params`` of the ObsTerm):
        object_shapes: The object's collision shapes, a tuple of CappedCylinder.
        object_cfg: The object, default ``SceneEntityCfg("syringe")``.
        robot_cfg: The hand, default ``SceneEntityCfg("robot")``.
        max_deformation: The gel's thickness [m]: no pixel reads more. Also caps the odd frame in which the solver
            lets the object sink deep into the hand.
        gel_layer: Thickness [m] of a soft layer imagined on top of the collision surface, which the physics does
            not see. 0 gives TactileSim's reading: the overlap of the object with the undeformed pad, along the
            pixel's ray. MJWarp's contacts are far stiffer than a gel, though: a light touch (the thumb on the
            plunger's pad, 1 N) sinks only about 10 micrometres, and its patch, half a millimetre across, falls
            between two pixels. With a layer, a pixel inside the object reads ``gel_layer`` + its overlap, and a pixel
            within ``gel_layer`` of the object reads ``gel_layer`` - its distance: the layer is pressed in wherever
            the object comes that close, so a light touch shows as a patch a few pixels wide.
        pool_size: Each pad's image is shrunk by taking the largest value of every ``pool_size`` x ``pool_size``
            block (max-pooling). 1 keeps every pixel. Taking the maximum, not the mean, keeps a touch that falls on
            one pixel of the block at full strength; the policy loses where in the block it fell, not that it fell.
            Every pad's rows and columns must be multiples of it.
        saturation_depth: If given [m], the term returns ``tanh(deformation / saturation_depth)``, 0 to 1, instead of
            millimetres. The pushes span two orders of magnitude (micrometres for the syringe resting on the palm,
            0.3 mm for a firm grip), and a network reads such inputs badly; tanh keeps the light touches visible
            and stops the firm ones from swamping them.
        pad_map_path: The JSON written by ``scripts/assets/make_gel_pad_map.py``.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self.pads: tuple[GelPad, ...] = load_gel_pads(params.get("pad_map_path", GEL_PAD_MAP_PATH))
        robot = env.scene[params.get("robot_cfg", SceneEntityCfg("robot")).name]
        target = env.scene[params.get("object_cfg", SceneEntityCfg("syringe")).name]
        self.object_shapes: tuple[CappedCylinder, ...] = tuple(params["object_shapes"])

        pool_size = params.get("pool_size", 1)
        for pad in self.pads:
            if pad.rows % pool_size or pad.columns % pool_size:
                raise ValueError(
                    f"pool_size must divide every pad's rows and columns; pad '{pad.name}' is"
                    f" {pad.rows} x {pad.columns}, pool_size is {pool_size}."
                )

        # For every pixel: which hand link carries it, as an index into the robot's bodies.
        pad_bodies = sorted({pad.body for pad in self.pads})
        body_ids, _ = robot.find_bodies(pad_bodies, preserve_order=True)
        body_id_of = dict(zip(pad_bodies, body_ids))
        self.pixel_body_ids = torch.tensor(
            [body_id_of[pad.body] for pad in self.pads for _ in range(pad.num_pixels)], device=env.device
        )

        # Every pixel's undeformed point, ray and validity, in its link's frame, all pads in one list.
        self.pixel_points_b = torch.cat(
            [torch.from_numpy(pad.surface_points.reshape(-1, 3)) for pad in self.pads]
        ).to(env.device)
        self.pixel_rays_b = torch.cat(
            [torch.from_numpy(pad.ray_directions.reshape(-1, 3)) for pad in self.pads]
        ).to(env.device)
        self.pixel_valid = torch.cat([torch.from_numpy(pad.valid.reshape(-1)) for pad in self.pads]).to(env.device)

        # For every shape of the object: which of the object's bodies carries it.
        self.shape_body_ids = [target.find_bodies(shape.body)[0][0] for shape in self.object_shapes]

        self.num_pixels = len(self.pixel_points_b)
        self.last_deformation = torch.zeros(env.num_envs, self.num_pixels, device=env.device)
        """The latest result at full resolution [mm], before pooling and squashing, kept for viewers and plots."""

    def __call__(
        self,
        env: ManagerBasedEnv,
        object_shapes: tuple[CappedCylinder, ...],
        object_cfg: SceneEntityCfg = SceneEntityCfg("syringe"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        max_deformation: float = 0.003,
        gel_layer: float = 0.0,
        pool_size: int = 1,
        saturation_depth: float | None = None,
        pad_map_path: str = str(GEL_PAD_MAP_PATH),
    ) -> torch.Tensor:
        pixel_points_w, pixel_rays_w = self._pixels_in_world(env.scene[robot_cfg.name])
        deformation = self._deepest_push(env.scene[object_cfg.name], pixel_points_w, pixel_rays_w, gel_layer)

        # A pixel whose ray missed the pad (past a fingertip's edge) has no gel under it.
        deformation = deformation.clamp(max=max_deformation) * self.pixel_valid
        self.last_deformation = deformation * METRES_TO_MILLIMETRES

        if pool_size > 1:
            deformation = self._max_pool(deformation, pool_size)
        if saturation_depth is None:
            return deformation * METRES_TO_MILLIMETRES
        return torch.tanh(deformation / saturation_depth)

    def _pixels_in_world(self, robot) -> tuple[torch.Tensor, torch.Tensor]:
        """Every pixel's undeformed point [m] and ray direction in the world, each (num_envs, num_pixels, 3)."""
        num_envs = robot.num_instances
        link_positions = robot.data.body_link_pos_w.torch[:, self.pixel_body_ids]
        link_orientations = robot.data.body_link_quat_w.torch[:, self.pixel_body_ids]
        pixel_points_w = link_positions + quat_apply(link_orientations, self.pixel_points_b.expand(num_envs, -1, -1))
        pixel_rays_w = quat_apply(link_orientations, self.pixel_rays_b.expand(num_envs, -1, -1))
        return pixel_points_w, pixel_rays_w

    def _deepest_push(
        self, target, pixel_points_w: torch.Tensor, pixel_rays_w: torch.Tensor, gel_layer: float
    ) -> torch.Tensor:
        """How far the object has pushed each pixel in [m], the deepest over its shapes, (num_envs, num_pixels)."""
        num_envs = pixel_points_w.shape[0]
        deformation = torch.zeros(num_envs, self.num_pixels, device=pixel_points_w.device)
        for shape, body_id in zip(self.object_shapes, self.shape_body_ids):
            # Pixels in the frame of the body this shape is fixed to.
            body_position = target.data.body_link_pos_w.torch[:, body_id].unsqueeze(1)
            body_orientation = target.data.body_link_quat_w.torch[:, body_id].unsqueeze(1)
            body_orientation = body_orientation.expand(-1, self.num_pixels, -1)
            points_in_body = quat_apply_inverse(body_orientation, pixel_points_w - body_position)
            rays_in_body = quat_apply_inverse(body_orientation, pixel_rays_w)

            start = torch.tensor(shape.start, device=pixel_points_w.device)
            end = torch.tensor(shape.end, device=pixel_points_w.device)
            depth = depth_inside_capped_cylinder(
                points_in_body.reshape(-1, 3), rays_in_body.reshape(-1, 3), start, end, shape.radius
            )

            # With a gel layer: pixels inside the object add the layer's full thickness, pixels near it part of it.
            if gel_layer > 0.0:
                gap = distance_outside_capped_cylinder(points_in_body.reshape(-1, 3), start, end, shape.radius)
                depth = torch.where(depth > 0.0, gel_layer + depth, (gel_layer - gap).clamp(min=0.0))
            deformation = torch.maximum(deformation, depth.view(num_envs, self.num_pixels))
        return deformation

    def _max_pool(self, deformation: torch.Tensor, pool_size: int) -> torch.Tensor:
        """Shrink each pad's image by taking the maximum of every pool_size x pool_size block; flatten them again."""
        pooled_pads = []
        for pad_image in self.images(deformation).values():
            pooled = torch.nn.functional.max_pool2d(pad_image.unsqueeze(1), kernel_size=pool_size)
            pooled_pads.append(pooled.flatten(start_dim=1))
        return torch.cat(pooled_pads, dim=1)

    def images(self, deformation: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Cut a full-resolution row back into one image per pad, keyed by pad name.

        Args:
            deformation: Shape (num_envs, num_pixels). Defaults to the latest result, in mm.

        Returns:
            Each pad's image, shape (num_envs, rows, columns), in the units of ``deformation``.
        """
        if deformation is None:
            deformation = self.last_deformation
        images = {}
        first_pixel = 0
        for pad in self.pads:
            pad_pixels = deformation[:, first_pixel : first_pixel + pad.num_pixels]
            images[pad.name] = pad_pixels.reshape(-1, pad.rows, pad.columns)
            first_pixel += pad.num_pixels
        return images
