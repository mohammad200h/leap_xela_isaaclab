"""Lay out the pixels of the simulated camera-based (GelSight-like) tactile pads of LEAP-XELA (Lesson 24).

The real hand carries 18 XELA patches: a curved 30-taxel patch on each fingertip, eleven flat 4x4 patches on the
finger links and the finger bases, and three flat 4x6 patches on the palm. The course pretends each one is a
camera-based sensor like the Sharpa fingertip of https://tactilesim.github.io/ : a soft gel with a camera behind
it, which reports how far the gel surface was pushed in at every pixel (a "deformation map").

This script decides, once and offline, where those pixels sit and which way each one looks. Every pad is a camera
inside the hand looking out at its gel:

* a flat pad (finger links, finger bases, palm) has a camera far behind it, so all its rays are parallel and
  perpendicular to the pad (an orthographic camera): a regular grid over the patch's footprint;
* a fingertip pad wraps around the tip, so it gets a pinhole camera a few mm behind the taxels, whose rays fan out
  and also reach the sides of the tip, where a grip on the barrel touches.

For every pixel's ray, the pixel sits where the ray leaves the hand's collision geometry: that is the undeformed gel
surface, the one the simulated object can touch. It is not the taxels' own surface: on the finger links the model's
pad collision boxes stick out 10 to 16 mm beyond the real taxels.

The patches' positions, sizes and normals come from the real XELA taxel layout
(``leapXELA_model/leapxela/taxel_layout.py``).

At run time the sensor (``sensors/gel_pads``) only has to check, for each pixel, how far the object has pushed past
that surface along the pixel's ray, towards its camera.

Output: ``assets/data/gel_pads.json``, with everything in the frame of the link each pad is attached to.

Run with the project's venv:  python scripts/assets/make_gel_pad_map.py
"""

# No "from __future__ import annotations" here: the lessons load this script with importlib without registering it in
# sys.modules, and @dataclass then fails to resolve annotations written as strings.
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import trimesh

PROJECT_DIR = Path(__file__).resolve().parents[2]
MJCF_PATH = PROJECT_DIR / "leapXELA_model" / "leapXela_generated_mjx_CoACD.xml"
"""The model the hand's USD was converted from (scripts/assets/mjcf_to_usd.py), so its link frames are the USD's."""

XELA_LAYOUT_DIR = PROJECT_DIR / "leapXELA_model" / "leapxela"
"""Holds taxel_layout.py, which builds the real sensor's 368 taxel poses."""

OUTPUT_PATH = PROJECT_DIR / "src" / "leap_xela_isaaclab" / "assets" / "data" / "gel_pads.json"

PAD_RESOLUTION = {
    # XELA patch kind: (rows, columns) of pixels
    "fingertip": (24, 24),
    "4x4": (12, 12),
    "4x6": (16, 24),
}
"""Pixels per pad. A real camera-based pad has far more (the Sharpa fingertip images 240 x 240). These give a pitch of
about 2.7 mm on the fingertips, 1.6 mm on the finger pads and 1.8 mm on the palm: finer than the contacts they must
catch. A firm fingertip grip on the barrel touches a patch about 3 mm wide, the barrel resting on the palm a line
only about 1 mm wide, which a coarser grid would often miss between two pixels. (The policy does not get all these
pixels: see ``pool_size`` in sensors/gel_pads/deformation.py.)"""

TAXEL_GRID = {"fingertip": (6, 6), "4x4": (4, 4), "4x6": (4, 6)}
"""Rows and columns of the real patch's taxels. The fingertip's 30 taxels fill a 6 x 6 grid with its corners cut."""

FLAT_PAD_MARGIN = 0.5
"""How far a flat pad's pixel grid reaches beyond the outermost taxels, in taxel pitches. 0.5 makes the grid cover
each edge taxel's own cell."""

FINGERTIP_CAMERA_DEPTH = 0.008
"""How far behind the fingertip taxels' centre its camera sits, along their mean normal [m]. The tip's collision skin
is about 15 mm deep there, so 8 mm keeps the camera inside the fingertip, and the fan of rays from that point reaches
the sides of the tip."""

FINGERTIP_ANGLE_MARGIN = 0.5
"""How far the fingertip camera's view reaches beyond the outermost taxels, in taxel pitches (angular)."""

RAY_START_OUTSIDE = 0.030
"""How far outside the taxels a flat pad's rays start [m]. Must be farther than any collision surface sticks out
beyond the taxels (16 mm on the thumb), or the ray would start inside the hand and miss that surface."""

MAX_SURFACE_DEPTH = 0.040
"""A ray that travels farther than this before it meets the pad has missed it [m]. Its pixel is marked invalid and
always reads 0."""

XELA_BODY_TO_MODEL_BODY = {
    # taxel_layout.py names links after its own robot.xml; the course's model names them after the finger.
    "leap_hand_xela_back_cover": "palm",
    "p3_unified": "rf_px",
    "p2_unified": "rf_md",
    "finger": "rf_ds",
    "p3_unified_2": "mf_px",
    "p2_unified_2": "mf_md",
    "finger_2": "mf_ds",
    "p3_unified_3": "if_px",
    "p2_unified_3": "if_md",
    "finger_3": "if_ds",
    "thp1_unified": "th_px",
    "thumb": "th_ds",
}

PAD_NAMES = {
    # XELA patch: name used by the course (finger or palm, then where on it)
    "tip_if": "if_tip",
    "tip_mf": "mf_tip",
    "tip_rf": "rf_tip",
    "tip_th": "th_tip",
    "4_4_9": "if_distal",
    "4_4_7": "mf_distal",
    "4_4_5": "rf_distal",
    "4_4_11": "th_distal",
    "4_4_8": "if_proximal",
    "4_4_6": "mf_proximal",
    "4_4_4": "rf_proximal",
    "4_4_10": "th_proximal",
    "4_4_3": "if_base",
    "4_4_1": "mf_base",
    "4_4_2": "rf_base",
    "4_6_2": "palm_top_left",
    "4_6_3": "palm_top_right",
    "4_6_1": "palm_bottom",
}
"""Also the order in which the sensor reports the pads: fingertips, then the finger links, then the palm."""


@dataclass
class Patch:
    """One XELA patch, read from the real taxel layout."""

    xela_name: str
    kind: str
    """"fingertip", "4x4" or "4x6"."""
    body: str
    """The model's link it is attached to."""
    taxel_positions: np.ndarray
    """Taxel centres in the link's frame [m], shape (num_taxels, 3)."""
    outward_normal: np.ndarray
    """Mean outward normal of the taxels, unit length, link frame, shape (3,)."""


@dataclass
class PixelRays:
    """Where each pixel's ray starts and which way it goes, before it is traced against the hand."""

    origins: np.ndarray
    """Shape (rows, columns, 3), link frame [m]."""
    directions: np.ndarray
    """Unit vectors pointing OUT of the hand, towards the gel surface from behind, shape (rows, columns, 3)."""
    trace_from_outside: bool
    """True: the rays start outside the hand and the pixel is the first surface they meet coming in (flat pads).
    False: they start inside, at the camera, and the pixel is where they finally leave the hand (fingertips)."""


def read_xela_patches() -> list[Patch]:
    """Read the 18 patches of the real sensor from taxel_layout.py, in the order of PAD_NAMES."""
    sys.path.insert(0, str(XELA_LAYOUT_DIR))
    from taxel_layout import build_layout, quat_rotate

    taxels_by_patch: dict[str, list] = {}
    for taxel in build_layout().entries:
        taxels_by_patch.setdefault(taxel.patch, []).append(taxel)

    patches = []
    for xela_name in PAD_NAMES:
        taxels = taxels_by_patch[xela_name]
        # Each taxel's frame has its +z pointing out of the skin.
        normals = np.array([quat_rotate(np.asarray(taxel.quat), np.array([0.0, 0.0, 1.0])) for taxel in taxels])
        mean_normal = normals.mean(axis=0)
        if xela_name.startswith("tip"):
            kind = "fingertip"
        else:
            kind = "4x4" if xela_name.startswith("4_4") else "4x6"
        patches.append(
            Patch(
                xela_name=xela_name,
                kind=kind,
                body=XELA_BODY_TO_MODEL_BODY[taxels[0].body],
                taxel_positions=np.array([taxel.pos for taxel in taxels]),
                outward_normal=mean_normal / np.linalg.norm(mean_normal),
            )
        )
    return patches


def collision_meshes_of_body(model: mujoco.MjModel, body_name: str) -> list[tuple[str, trimesh.Trimesh]]:
    """Every collision geom of a link, as a triangle mesh in the link's frame, with the geom's name.

    Mesh geoms become their convex hull, because that is the shape MuJoCo (and MJWarp) collides with, whatever the
    mesh file holds. Only boxes and meshes occur on this hand's links.
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    meshes = []
    for geom_id in range(model.ngeom):
        collides = model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]
        if model.geom_bodyid[geom_id] != body_id or not collides:
            continue

        # The geom's shape in its own frame.
        geom_type = model.geom_type[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            shape = trimesh.creation.box(extents=2.0 * model.geom_size[geom_id])
        elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[geom_id]
            first_vertex = model.mesh_vertadr[mesh_id]
            vertices = model.mesh_vert[first_vertex : first_vertex + model.mesh_vertnum[mesh_id]]
            shape = trimesh.Trimesh(vertices=vertices).convex_hull
        else:
            raise ValueError(f"Geom {geom_id} of '{body_name}' has type {geom_type}; only boxes and meshes are handled.")

        # Move it into the link's frame.
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
        geom_to_body = np.eye(4)
        geom_to_body[:3, :3] = rotation.reshape(3, 3)
        geom_to_body[:3, 3] = model.geom_pos[geom_id]
        shape.apply_transform(geom_to_body)

        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f"#{geom_id}"
        meshes.append((geom_name, shape))
    return meshes


def is_pad_geom(geom_name: str) -> bool:
    """True for the geoms that model the XELA skin: the pad boxes (uspa...) and the fingertip skin meshes."""
    return "uspa" in geom_name or "tip" in geom_name


def patch_axes(patch: Patch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The patch's centre and its two in-plane directions: the long side (columns) and the short side (rows).

    Found as the two directions in which the taxels spread most (a principal-component fit), after removing their
    spread along the normal. The pair is flipped if needed so that (row axis, column axis, normal) is right-handed,
    giving every pad's image the same handedness.
    """
    centre = patch.taxel_positions.mean(axis=0)
    offsets = patch.taxel_positions - centre
    offsets_in_plane = offsets - np.outer(offsets @ patch.outward_normal, patch.outward_normal)
    _, _, principal_axes = np.linalg.svd(offsets_in_plane, full_matrices=False)
    column_axis, row_axis = principal_axes[0], principal_axes[1]
    if np.dot(np.cross(row_axis, column_axis), patch.outward_normal) < 0:
        row_axis = -row_axis
    return centre, row_axis, column_axis


def spread_with_margin(coordinates: np.ndarray, num_taxels: int, margin: float) -> tuple[float, float]:
    """The range the taxels' coordinates cover, widened by ``margin`` taxel pitches on each side."""
    pitch = np.ptp(coordinates) / (num_taxels - 1)
    return coordinates.min() - margin * pitch, coordinates.max() + margin * pitch


def cell_centres(value_range: tuple[float, float], num_cells: int) -> np.ndarray:
    """The centres of ``num_cells`` equal cells that split ``value_range``."""
    steps = (np.arange(num_cells) + 0.5) / num_cells
    return value_range[0] + steps * (value_range[1] - value_range[0])


def flat_pad_rays(patch: Patch) -> PixelRays:
    """Orthographic camera: parallel rays on a regular grid over the patch's footprint, coming in along the normal."""
    rows, columns = PAD_RESOLUTION[patch.kind]
    taxel_rows, taxel_columns = TAXEL_GRID[patch.kind]
    centre, row_axis, column_axis = patch_axes(patch)

    # The footprint, in the patch's plane.
    offsets = patch.taxel_positions - centre
    row_range = spread_with_margin(offsets @ row_axis, min(taxel_rows, taxel_columns), FLAT_PAD_MARGIN)
    column_range = spread_with_margin(offsets @ column_axis, max(taxel_rows, taxel_columns), FLAT_PAD_MARGIN)

    # Pixel centres in a plane RAY_START_OUTSIDE outside the taxels: rows along the short axis, columns along the long.
    row_offsets = cell_centres(row_range, rows)
    column_offsets = cell_centres(column_range, columns)
    pixels_in_plane = (
        centre + row_offsets[:, None, None] * row_axis + column_offsets[None, :, None] * column_axis
    )
    origins = pixels_in_plane + RAY_START_OUTSIDE * patch.outward_normal
    directions = np.broadcast_to(patch.outward_normal, origins.shape).copy()
    return PixelRays(origins=origins, directions=directions, trace_from_outside=True)


def fingertip_rays(patch: Patch) -> PixelRays:
    """Pinhole camera inside the fingertip: rays fanning out over the taxels, on a grid of two angles.

    The camera looks along the taxels' mean normal. A ray's direction is given by two angles: how far it tilts
    towards the patch's long side, and how far towards its short side. The grid spans the angles at which the
    camera sees the taxels, plus a margin.
    """
    rows, columns = PAD_RESOLUTION[patch.kind]
    centre, row_axis, column_axis = patch_axes(patch)
    forward = patch.outward_normal
    camera = centre - FINGERTIP_CAMERA_DEPTH * forward

    # The angles at which the camera sees each taxel.
    to_taxels = patch.taxel_positions - camera
    column_angles = np.arctan2(to_taxels @ column_axis, to_taxels @ forward)
    row_angles = np.arctan2(to_taxels @ row_axis, np.linalg.norm(to_taxels - np.outer(to_taxels @ row_axis, row_axis), axis=1))
    taxel_rows, taxel_columns = TAXEL_GRID[patch.kind]
    column_range = spread_with_margin(column_angles, taxel_columns, FINGERTIP_ANGLE_MARGIN)
    row_range = spread_with_margin(row_angles, taxel_rows, FINGERTIP_ANGLE_MARGIN)

    # One ray per pixel: turn towards the long side first, then tilt towards the short side.
    column_grid, row_grid = np.meshgrid(cell_centres(column_range, columns), cell_centres(row_range, rows))
    in_forward_column_plane = (
        np.cos(column_grid)[..., None] * forward + np.sin(column_grid)[..., None] * column_axis
    )
    directions = np.cos(row_grid)[..., None] * in_forward_column_plane + np.sin(row_grid)[..., None] * row_axis
    origins = np.broadcast_to(camera, directions.shape).copy()
    return PixelRays(origins=origins, directions=directions, trace_from_outside=False)


def find_gel_surface(
    rays: PixelRays, link_meshes: list[tuple[str, trimesh.Trimesh]]
) -> tuple[np.ndarray, np.ndarray]:
    """Trace every pixel's ray against the link's collision geoms and return where it meets the outer surface.

    Rays traced from outside (flat pads) take the FIRST surface they meet. Rays from a camera inside the link
    (fingertips) take the LAST one, where they leave the union of the link's overlapping convex parts. Either way
    the pixel is valid when that surface belongs to a pad geom and lies within MAX_SURFACE_DEPTH.

    Returns:
        Surface points, link frame [m], shape (rows, columns, 3), and the valid mask, shape (rows, columns).
    """
    grid_shape = rays.origins.shape[:2]
    origins = rays.origins.reshape(-1, 3)
    # Flat pads: the rays come in, against the outward direction.
    directions = rays.directions.reshape(-1, 3) * (-1.0 if rays.trace_from_outside else 1.0)
    num_rays = len(origins)

    # The chosen hit over all of the link's geoms, and whether that geom is part of the pad.
    no_hit = np.inf if rays.trace_from_outside else -np.inf
    chosen_distance = np.full(num_rays, no_hit)
    hit_is_pad = np.zeros(num_rays, dtype=bool)
    for geom_name, mesh in link_meshes:
        hit_points, ray_ids, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=True)
        # trimesh returns a flat empty array, not shape (0, 3), when no ray hits this geom.
        if len(ray_ids) == 0:
            continue
        hit_distances = ((hit_points - origins[ray_ids]) * directions[ray_ids]).sum(axis=1)
        for ray_id, distance in zip(ray_ids, hit_distances):
            if distance < 0.0:
                continue
            better = distance < chosen_distance[ray_id] if rays.trace_from_outside else distance > chosen_distance[ray_id]
            if better:
                chosen_distance[ray_id] = distance
                hit_is_pad[ray_id] = is_pad_geom(geom_name)

    max_distance = RAY_START_OUTSIDE + MAX_SURFACE_DEPTH if rays.trace_from_outside else MAX_SURFACE_DEPTH
    valid = hit_is_pad & np.isfinite(chosen_distance) & (chosen_distance <= max_distance)
    # Invalid pixels stay at their ray's origin, so the arrays stay rectangular. Their reading is always 0.
    safe_distance = np.where(valid, chosen_distance, 0.0)
    surface = origins + safe_distance[:, None] * directions
    return surface.reshape(*grid_shape, 3), valid.reshape(grid_shape)


def median_neighbour_spacing(surface: np.ndarray, valid: np.ndarray) -> float:
    """Median distance between neighbouring valid pixels along the rows [m]: the pad's effective pixel pitch."""
    neighbours_valid = valid[:, 1:] & valid[:, :-1]
    spacing = np.linalg.norm(surface[:, 1:] - surface[:, :-1], axis=-1)
    return float(np.median(spacing[neighbours_valid]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    pads = []
    for patch in read_xela_patches():
        rays = fingertip_rays(patch) if patch.kind == "fingertip" else flat_pad_rays(patch)
        surface, valid = find_gel_surface(rays, collision_meshes_of_body(model, patch.body))
        pad_name = PAD_NAMES[patch.xela_name]
        pixel_pitch = median_neighbour_spacing(surface, valid)
        print(
            f"{pad_name:15s} on {patch.body:6s} {valid.shape[0]:2d}x{valid.shape[1]:<2d} pixels,"
            f" {valid.mean():4.0%} valid, pitch {pixel_pitch * 1000:.1f} mm"
        )
        pads.append(
            {
                "name": pad_name,
                "xela_patch": patch.xela_name,
                "body": patch.body,
                "rows": int(valid.shape[0]),
                "columns": int(valid.shape[1]),
                "pixel_pitch": pixel_pitch,
                "surface_points": surface.tolist(),
                # Each pixel measures along this direction: into the hand, towards its camera.
                "ray_directions": (-rays.directions).tolist(),
                "valid": valid.tolist(),
            }
        )

    args.output.write_text(json.dumps({"source": str(MJCF_PATH.name), "pads": pads}, indent=1))
    total_pixels = sum(pad["rows"] * pad["columns"] for pad in pads)
    print(f"Wrote {len(pads)} pads, {total_pixels} pixels, to {args.output}")


if __name__ == "__main__":
    main()
