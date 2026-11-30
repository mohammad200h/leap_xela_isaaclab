"""Build the XELA fingertip taxel map from the hand USD (Lesson 12).

    python scripts/assets/make_taxel_map.py            # writes src/leap_xela_isaaclab/assets/data/xela_taxels.json

Each fingertip of the LEAP-XELA model carries 24 marker sites on its XELA skin (MJCF sites named
``*_uSCuALHA_*construction_line_*``; the converter turns them into small non-colliding ``Sphere`` prims).
This tool takes them as the taxel centres and gives each one an outward unit normal, all in the frame of
the fingertip body (``th_ds``, ``if_ds``, ``mf_ds``, ``rf_ds``).

Why normals come from a convex hull: MuJoCo (and so MJWarp) collides with the *convex hull* of each
mesh geom, so the hull is the surface that contacts actually touch. The skin is split into several convex
parts that overlap, and the nearest triangle of the raw meshes is sometimes an inside face of that
overlap. One hull over all the skin parts' vertices has no inside faces. Its flat back cap, which faces
the finger base (+Y), is not skin, so it is dropped.

Only ``if_ds`` and ``th_ds`` carry the sites in the model. ``mf_ds`` and ``rf_ds`` have the same skin in
the same place in their body frame (checked below), so they reuse the index finger's taxels.

Needs only ``pxr``, ``numpy`` and ``scipy``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

FINGERTIP_BODY_NAMES = ("th_ds", "if_ds", "mf_ds", "rf_ds")
"""Order of the fingers in the map. Same order as ``FINGERTIP_SITES`` in ``assets/leap_xela.py``."""

TEMPLATE_BODY = "if_ds"
"""Fingertip whose sites are reused for fingers that have none (``mf_ds``, ``rf_ds``)."""

CAP_NORMAL_Y = 0.7
"""Hull faces whose normal has a +Y component above this face the finger base: not skin."""

NORMAL_AVERAGE_RADIUS = 1.5e-3
"""Hull faces within this distance (m) of a taxel's nearest face are averaged into its normal."""


def body_from(prim: Usd.Prim, body: Usd.Prim) -> np.ndarray:
    """4x4 transform from ``prim``'s frame to ``body``'s frame (USD row-vector convention: ``[p, 1] @ M``)."""
    to_world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    world_to_body = np.array(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
    return to_world @ world_to_body


def canonical_taxel_name(site_name: str) -> str | None:
    """``c0``..``c9`` for the centre line, ``a1_1``..``a1_8`` and ``a2_1``..``a2_6`` for the two arcs.

    The index finger names its arcs ``h1``/``h2`` and the thumb ``v1``/``v2``; both map to ``a1``/``a2``.
    """
    m = re.search(r"(?:_(h1|h2|v1|v2))?_construction_line_(\d+)$", site_name)
    if m is None:
        return None
    arc, k = m.groups()
    return f"c{k}" if arc is None else f"a{arc[1]}_{k}"


def taxel_order() -> list[str]:
    return [f"c{k}" for k in range(10)] + [f"a1_{k}" for k in range(1, 9)] + [f"a2_{k}" for k in range(1, 7)]


def taxel_sites(body: Usd.Prim) -> dict[str, np.ndarray]:
    """Taxel name -> site position in the body frame (m)."""
    sites = {}
    for prim in Usd.PrimRange(body):
        name = canonical_taxel_name(prim.GetName())
        if name is not None:
            sites[name] = body_from(prim, body)[3, :3]
    return sites


def skin_points(body: Usd.Prim) -> np.ndarray:
    """Vertices (body frame) of the body's colliding skin meshes: the collision meshes named ``*tip*``."""
    pts = []
    for prim in Usd.PrimRange(body):
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI) and "tip" in prim.GetName():
            p = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            pts.append((np.c_[p, np.ones(len(p))] @ body_from(prim, body))[:, :3])
    if not pts:
        raise RuntimeError(f"no colliding skin mesh ('*tip*') under {body.GetPath()}")
    return np.concatenate(pts)


def closest_points_on_triangles(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Closest point to ``p`` (3,) on each triangle of ``tris`` (T, 3, 3). Ericson, Real-Time Collision Detection 5.1.5."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    safe = lambda x: np.where(x == 0.0, 1e-30, x)  # noqa: E731
    denom = 1.0 / safe(va + vb + vc)
    out = a + ab * (vb * denom)[:, None] + ac * (vc * denom)[:, None]  # inside the face
    t = d4 - d3
    regions = [
        ((va <= 0) & (t >= 0) & (d5 - d6 >= 0), b + (c - b) * (t / safe(t + d5 - d6))[:, None]),  # edge bc
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / safe(d2 - d6))[:, None]),  # edge ac
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / safe(d1 - d3))[:, None]),  # edge ab
        ((d6 >= 0) & (d5 <= d6), c),  # vertex c
        ((d3 >= 0) & (d4 <= d3), b),  # vertex b
        ((d1 <= 0) & (d2 <= 0), a),  # vertex a
    ]
    for mask, value in regions:
        out[mask] = value[mask]
    return out


def outward_normals(points: np.ndarray, skin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normal of the skin's convex hull at each point, and each point's distance to the hull (m)."""
    hull = ConvexHull(skin)
    tris, normals = hull.points[hull.simplices], hull.equations[:, :3]  # qhull normals point outward
    keep = normals[:, 1] < CAP_NORMAL_Y
    tris, normals = tris[keep], normals[keep]
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    out, dist = [], []
    for p in points:
        d = np.linalg.norm(closest_points_on_triangles(p, tris) - p, axis=1)
        w = area * (d <= d.min() + NORMAL_AVERAGE_RADIUS)
        n = (w[:, None] * normals).sum(0)
        out.append(n / np.linalg.norm(n))
        dist.append(d.min())
    return np.array(out), np.array(dist)


def build_taxel_map(usd_path: str | Path, body_names=FINGERTIP_BODY_NAMES) -> dict:
    stage = Usd.Stage.Open(str(usd_path))
    bodies = {p.GetName(): p for p in stage.Traverse() if p.GetName() in body_names and p.HasAPI(UsdPhysics.RigidBodyAPI)}
    missing = set(body_names) - set(bodies)
    if missing:
        raise RuntimeError(f"fingertip bodies not found in {usd_path}: {sorted(missing)}")

    names = taxel_order()
    positions, normals, distances, sources = [], [], [], []
    for body_name in body_names:
        body = bodies[body_name]
        sites = taxel_sites(body)
        source = body_name
        if not sites:
            # Reuse the template finger's sites, but only if the skin really is the same in both body frames.
            template_skin, skin = skin_points(bodies[TEMPLATE_BODY]), skin_points(body)
            if template_skin.shape != skin.shape or not np.allclose(template_skin, skin, atol=1e-6):
                raise RuntimeError(f"{body_name} has no taxel sites and its skin differs from {TEMPLATE_BODY}'s")
            sites, source = taxel_sites(bodies[TEMPLATE_BODY]), TEMPLATE_BODY
        if sorted(sites) != sorted(names):
            raise RuntimeError(f"{body_name}: expected taxels {names}, found {sorted(sites)}")
        p = np.array([sites[n] for n in names])
        n, d = outward_normals(p, skin_points(body))
        positions.append(p)
        normals.append(n)
        distances.append(d)
        sources.append(source)

    return {
        "usd": str(usd_path),
        "body_names": list(body_names),
        "site_source": sources,
        "taxel_names": names,
        "positions": np.round(np.array(positions), 6).tolist(),
        "normals": np.round(np.array(normals), 6).tolist(),
        "max_site_to_skin_distance_m": float(np.max(distances)),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    pkg = root / "src/leap_xela_isaaclab"
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--usd", default=str(pkg / "assets/data/leap_xela/leapXELA.usda"))
    parser.add_argument("--out", default=str(pkg / "assets/data/xela_taxels.json"))
    args = parser.parse_args()
    taxel_map = build_taxel_map(args.usd)
    Path(args.out).write_text(json.dumps(taxel_map, indent=1))
    n_f, n_t = len(taxel_map["body_names"]), len(taxel_map["taxel_names"])
    print(f"wrote {args.out}: {n_f} fingertips x {n_t} taxels, sites at most "
          f"{taxel_map['max_site_to_skin_distance_m'] * 1000:.2f} mm from the skin hull")


if __name__ == "__main__":
    main()
