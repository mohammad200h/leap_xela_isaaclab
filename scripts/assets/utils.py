
from __future__ import annotations

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pxr import Sdf, Usd, UsdGeom

def show(stage: Usd.Stage, path: str | None = None) -> None:
    """Print the .usda text of the stage's root layer, or of just one prim subtree."""
    layer = stage.GetRootLayer()
    if path is None:
        print(layer.ExportToString())
        return
    tmp = Sdf.Layer.CreateAnonymous(".usda")
    name = Sdf.Path(path).name
    Sdf.CopySpec(layer, Sdf.Path(path), tmp, Sdf.Path("/" + name))
    text = tmp.ExportToString()
    print(f"# --- {path} ---")
    print(text.split("\n", 2)[2].strip() if text.startswith("#usda") else text)



def draw_faces(points, counts, indices, colors=None, title: str = "", show_points: bool = False) -> None:
    """Draw polygons with matplotlib. `colors`: one RGB per face, or None for grey."""
    polys, start = [], 0
    for c in counts:
        polys.append([tuple(points[i]) for i in indices[start : start + c]])
        start += c
    fc = [tuple(c) for c in colors] if colors is not None else [(0.75, 0.75, 0.75)] * len(polys)
    fig = plt.figure(figsize=(4.5, 4.5))
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(polys, facecolors=fc, edgecolors="k", linewidths=0.8, alpha=0.95))
    if show_points:
        xs, ys, zs = zip(*[tuple(p) for p in points])
        ax.scatter(xs, ys, zs, color="k", s=12)
        for i, p in enumerate(points):
            ax.text(*tuple(p), f" {i}", fontsize=7)
    lim = max(abs(v) for p in points for v in p) * 1.3
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=22, azim=35)  # looking from +X +Y +Z: you see the three bright faces
    ax.set_title(title)
    plt.show()


def draw_mesh(mesh: UsdGeom.Mesh, title: str = "") -> None:
    """Read a UsdGeom.Mesh back from the stage and draw it with its displayColor."""
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    pv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor")
    colors = pv.Get() if pv and pv.GetInterpolation() == UsdGeom.Tokens.uniform else None
    draw_faces(points, counts, indices, colors, title or str(mesh.GetPath()))
