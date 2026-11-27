
import os 
import sys
from pathlib import Path


from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from utils import show, draw_faces, draw_mesh


REPO_ROOT = Path(__file__).resolve().parents[2]   # scripts/assets/ -> repo root
OUT_DIR = REPO_ROOT / "src" / "leap_xela_isaaclab" / "assets" / "data" / "cube"

def cube(visulize = False, log_usd = False):
    ##### Creating stage and z-axis as up ######
    # https://docs.nvidia.com/learn-openusd/latest/stage-setting/stage.html
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    
    assert UsdGeom.GetStageUpAxis(stage) == "Z", "up axis should be Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0, "metersPerUnit should be 1.0"
    print("✅ stage is Z-up, in meters") if log_usd else None


    ##### Setting Cube as default Prime ######
    # https://docs.nvidia.com/learn-openusd/latest/stage-setting/prims.html
    # Xform is the prim's type. An Xform is a prim that has a position, rotation and scale, and nothing else. It has no shape of its own. Anything placed under it moves with it, the same way geoms inside a MuJoCo <body> move with the body.
    root = UsdGeom.Xform.Define(stage, "/Cube")
    
    # This line marks /Cube as the prim that gets used when something else loads this file.
    # root.GetPrim(). root is a UsdGeom.Xform handle. SetDefaultPrim wants the plain prim underneath it, so .GetPrim() unwraps it.
    stage.SetDefaultPrim(root.GetPrim())

    assert stage.GetDefaultPrim().GetPath() == "/Cube", "set the default prim to /Cube"
    print("✅ defaultPrim is /Cube") if log_usd else None
    
    show(stage) if log_usd else None
    
    ###### Adding Physics to Prim ######
    HALF = 0.0385          # half edge, meters (mjlab: size="0.0385 ...")
    EDGE = 2 * HALF
    MASS = 0.108           # kg

    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())

    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(MASS)
    I = MASS * EDGE**2 / 6
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(I, I, I))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))

    show(stage) if log_usd else None
    
    ####### Adding Collsion ######
    collider = UsdGeom.Cube.Define(stage,"/Cube/collision")
    collider.CreateSizeAttr(1.0)
    collider.AddScaleOp().Set(Gf.Vec3f(EDGE,EDGE,EDGE))
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

    show(stage) if log_usd else None
    ####### Adding Friction ######
    FRICTION = 0.3

    phys_mat = UsdShade.Material.Define(stage, "/Cube/PhysicsMaterial")
    mat_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
    mat_api.CreateStaticFrictionAttr(FRICTION)
    mat_api.CreateDynamicFrictionAttr(FRICTION)
    mat_api.CreateRestitutionAttr(FRICTION)

    # A PhysX-only attribute: apply its schema by name, then author the attribute
    phys_mat.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    phys_mat.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("max")

    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
        phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )
    show(stage, "/Cube/PhysicsMaterial") if log_usd else None

    ###### Adding Visual #####
    
    ### Mesh
    h = HALF
    FACES = [  # (normal n, in-plane u, in-plane v), with u x v = n
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),    # +X
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),   # -X
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),    # +Y
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),   # -Y
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),    # +Z
    ((0, 0, -1), (0, 1, 0), (1, 0, 0)),   # -Z
]

    points, counts, indices, normals = [], [], [], []
    for n, u, v in FACES:
        n, u, v = Gf.Vec3f(*n), Gf.Vec3f(*u), Gf.Vec3f(*v)
        first = len(points)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):   # CCW around the face
            points.append((n + u * su + v * sv) * h)
            normals.append(n)
        counts.append(4)
        indices.extend(range(first, first + 4))

    print(len(points), "points,", len(counts), "faces")
    
    draw_faces(points, counts, indices, title="all six faces (no colors yet)") if visulize else None


    mesh = UsdGeom.Mesh.Define(stage, "/Cube/visual")
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(Vt.Vec3fArray(points)))  # bounding box, used for culling
    draw_mesh(mesh) if visulize else None


    ### Color
    FACE_COLORS = [
    (0.90, 0.15, 0.15), (0.45, 0.05, 0.05),   # +X bright red,   -X dark red
    (0.15, 0.80, 0.20), (0.05, 0.40, 0.10),   # +Y bright green, -Y dark green
    (0.15, 0.35, 0.95), (0.05, 0.15, 0.45),   # +Z bright blue,  -Z dark blue
    ]
    color = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
    color.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in FACE_COLORS]))
    draw_mesh(mesh) if visulize else None

    ########## Renering #######
    look = UsdShade.Material.Define(stage, "/Cube/Looks/FaceColors")

    surface = UsdShade.Shader.Define(stage, "/Cube/Looks/FaceColors/PreviewSurface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)

    reader = UsdShade.Shader.Define(stage, "/Cube/Looks/FaceColors/ColorReader")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")

    # wire the graph: reader.result -> surface.diffuseColor, surface.surface -> material
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "result")
    look.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")

    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)   # no purpose = the render binding
    show(stage, "/Cube/Looks") if log_usd else None

    ##### Save Model To Disk #####
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cube_path = OUT_DIR / "cube.usda"
    stage.GetRootLayer().Export(str(cube_path))
    print("wrote", cube_path, f"({cube_path.stat().st_size} bytes)") if log_usd else None


    return stage

def goal_cube(cube_stage:Usd.Stage,log_usd = False ):
    goal = Usd.Stage.CreateInMemory()
    goal.GetRootLayer().TransferContent(cube_stage.GetRootLayer())   # an exact copy of the cube
    g = goal.GetPrimAtPath("/Cube")

    goal.RemovePrim("/Cube/collision")         # the collider
    goal.RemovePrim("/Cube/PhysicsMaterial")   # the physics material
    g.ClearMetadata("apiSchemas")              # the RigidBodyAPI + MassAPI list
    for name in [p.GetName() for p in g.GetAuthoredProperties() if p.GetName().startswith("physics:")]:
        g.RemoveProperty(name)

    show(goal) if log_usd else None

    goal_path = OUT_DIR / "goal_cube.usda"
    goal.GetRootLayer().Export(str(goal_path))
    print("wrote", goal_path) if log_usd else None

if __name__ == "__main__":
    
    stage = cube()
    goal_cube(stage)