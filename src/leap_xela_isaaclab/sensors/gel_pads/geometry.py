"""How far an object has pushed into a gel pad, along each pixel's ray: the core of the deformation map.

TactileSim (https://tactilesim.github.io/) moves each pixel of the undeformed pad surface inward along its
normal until it reaches the contact surface, and reports that distance. When the object is much stiffer
than the gel, the contact surface is the object's own surface. So a pixel's deformation is:

    0                                         if the pixel's point on the undeformed pad is outside the object,
    distance along the pixel's inward ray     if it is inside: how far the gel had to give way
    to where it leaves the object

Here the object is a set of capped cylinders (the syringe's collision shapes), for which that distance has a
closed form. So has the distance from a pixel OUTSIDE the object to its surface, which the optional gel layer needs
(``gel_layer`` in deformation.py). Everything is plain PyTorch, one row per pixel, so it runs on the GPU for all envs
at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import torch


# Not frozen: Isaac Lab's configclass walks every dataclass in an ObsTerm's params and sets its fields again
# (to resolve "{DIR}" strings), which a frozen dataclass refuses.
@dataclass
class CappedCylinder:
    """A solid cylinder with flat ends, fixed to one body of an articulation."""

    body: str
    """Name of the body it is attached to."""
    start: tuple[float, float, float]
    """Centre of one flat end, in the body's frame [m]."""
    end: tuple[float, float, float]
    """Centre of the other flat end, in the body's frame [m]."""
    radius: float
    """[m]"""


def read_collision_cylinders(mjcf_path: str | Path) -> tuple[CappedCylinder, ...]:
    """Every cylinder geom of an MJCF file that is written with ``fromto``, with the body it belongs to.

    Reading the shapes from the MJCF keeps the file the only place where the object's geometry is defined.
    Only cylinders given by ``fromto`` (the two end centres in the body's frame) are read; a cylinder given by
    ``pos``, ``quat`` and a half-length is refused rather than misread.
    """
    root = ElementTree.parse(mjcf_path).getroot()
    cylinders = []
    for body in root.iter("body"):
        # Only this body's own geoms, not those of the bodies nested inside it.
        for geom in body.findall("geom"):
            if geom.get("fromto") is None:
                if geom.get("type") == "cylinder":
                    raise ValueError(f"Cylinder '{geom.get('name')}' in {mjcf_path} has no fromto; only fromto is read.")
                continue
            fromto = [float(value) for value in geom.get("fromto").split()]
            cylinders.append(
                CappedCylinder(
                    body=body.get("name"),
                    start=tuple(fromto[:3]),
                    end=tuple(fromto[3:]),
                    radius=float(geom.get("size").split()[0]),
                )
            )
    if not cylinders:
        raise ValueError(f"No cylinder with fromto found in {mjcf_path}.")
    return tuple(cylinders)


def depth_inside_capped_cylinder(
    points: torch.Tensor,
    ray_directions: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    radius: float,
) -> torch.Tensor:
    """How far each ray travels from its point before it leaves the cylinder; 0 for points outside it.

    All inputs are in the same frame, for example the cylinder's body frame.

    Args:
        points: Ray origins [m], shape (num_rays, 3).
        ray_directions: Unit ray directions, shape (num_rays, 3).
        start: Centre of one flat end [m], shape (3,) or (num_rays, 3).
        end: Centre of the other flat end [m], same shape as ``start``.
        radius: Cylinder radius [m].

    Returns:
        Distance [m], shape (num_rays,).
    """
    # Split points and directions into a part along the cylinder's axis and a part across it.
    axis = end - start
    length = torch.linalg.norm(axis, dim=-1, keepdim=True)
    axis = axis / length
    from_start = points - start
    along_axis = (from_start * axis).sum(-1)
    across_axis = from_start - along_axis.unsqueeze(-1) * axis
    direction_along = (ray_directions * axis).sum(-1)
    direction_across = ray_directions - direction_along.unsqueeze(-1) * axis

    length = length.squeeze(-1)
    inside = (
        (along_axis >= 0.0)
        & (along_axis <= length)
        & ((across_axis * across_axis).sum(-1) <= radius * radius)
    )

    # Exit through the curved side: the larger root t of |across_axis + t * direction_across| = radius.
    # Inside the cylinder the product of the roots is <= 0, so this root is >= 0.
    quadratic_a = (direction_across * direction_across).sum(-1)
    quadratic_half_b = (across_axis * direction_across).sum(-1)
    quadratic_c = (across_axis * across_axis).sum(-1) - radius * radius
    discriminant = (quadratic_half_b * quadratic_half_b - quadratic_a * quadratic_c).clamp(min=0.0)
    # A ray parallel to the axis (quadratic_a = 0) never reaches the side.
    parallel_to_axis = quadratic_a < 1e-12
    exit_through_side = torch.where(
        parallel_to_axis,
        torch.full_like(quadratic_a, torch.inf),
        (-quadratic_half_b + discriminant.sqrt()) / quadratic_a.clamp(min=1e-12),
    )

    # Exit through a flat end: the one the ray is heading for.
    heading_to_end = direction_along > 1e-9
    heading_to_start = direction_along < -1e-9
    exit_through_cap = torch.full_like(along_axis, torch.inf)
    exit_through_cap = torch.where(heading_to_end, (length - along_axis) / direction_along, exit_through_cap)
    exit_through_cap = torch.where(heading_to_start, -along_axis / direction_along, exit_through_cap)

    exit_distance = torch.minimum(exit_through_side, exit_through_cap)
    return torch.where(inside, exit_distance, torch.zeros_like(exit_distance))


def distance_outside_capped_cylinder(
    points: torch.Tensor, start: torch.Tensor, end: torch.Tensor, radius: float
) -> torch.Tensor:
    """Shortest distance from each point to the cylinder's surface, for points outside it; 0 for points inside.

    How far the point sticks out beyond the radius and beyond the nearer flat end, combined: the straight distance
    to the nearest point of the solid cylinder.

    Args:
        points: [m], shape (num_points, 3).
        start, end: Centres of the two flat ends [m], shape (3,) or (num_points, 3).
        radius: [m]

    Returns:
        Distance [m], shape (num_points,).
    """
    axis = end - start
    length = torch.linalg.norm(axis, dim=-1, keepdim=True)
    axis = axis / length
    from_start = points - start
    along_axis = (from_start * axis).sum(-1)
    distance_from_axis = torch.linalg.norm(from_start - along_axis.unsqueeze(-1) * axis, dim=-1)

    beyond_radius = (distance_from_axis - radius).clamp(min=0.0)
    half_length = length.squeeze(-1) / 2
    beyond_ends = ((along_axis - half_length).abs() - half_length).clamp(min=0.0)
    return torch.sqrt(beyond_radius**2 + beyond_ends**2)
