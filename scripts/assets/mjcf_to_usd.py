"""Convert the LEAP-XELA MJCF to USD, then open it in Newton's viewer.

    uv run python scripts/assets/mjcf_to_usd.py            # convert + view
    uv run python scripts/assets/mjcf_to_usd.py --no-view  # convert only
    uv run python scripts/assets/mjcf_to_usd.py --view-only  # view existing USD

The viewer loads the USD the same way a simulator would (newton.ModelBuilder.add_usd),
so it also checks that bodies/joints/colliders survived the conversion.
Use the viewer's side panel to toggle collision shapes, joints, etc.
"""

import argparse
from pathlib import Path

import mujoco_usd_converter
import usdex.core
from pxr import Sdf, Usd

REPO_ROOT = Path(__file__).resolve().parents[2]  # scripts/assets/ -> repo root
MJCF_PATH = REPO_ROOT / "leapXELA_model" / "leapXela_generated_mjx_CoACD.xml"
OUT_DIR = REPO_ROOT / "src" / "leap_xela_isaaclab" / "assets" / "data" / "leap_xela"
USD_PATH = OUT_DIR / "leapXELA.usda"





def convert() -> Path:
    converter = mujoco_usd_converter.Converter()
    asset: Sdf.AssetPath = converter.convert(str(MJCF_PATH), str(OUT_DIR))
    stage: Usd.Stage = Usd.Stage.Open(asset.path)
    # modify further using Usd or usdex.core functionality
    usdex.core.saveStage(stage, comment="modified after conversion")
    return Path(asset.path)


def view(usd_path: Path, cam_dist: float = 0.5) -> None:
    import newton
    import newton.viewer
    import numpy as np
    import warp as wp

    builder = newton.ModelBuilder()
    builder.add_usd(str(usd_path))
    model = builder.finalize()
    print(f"bodies {model.body_count}, joints {model.joint_count}, dofs {model.joint_dof_count}, shapes {model.shape_count}")

    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)  # place bodies at the default joint pose

    viewer = newton.viewer.ViewerGL()
    viewer.set_model(model)

    # frame the hand: aim at the mean body position from `cam_dist` metres away
    # (Z-up: yaw is around Z from +X, pitch is elevation; negative pitch looks down)
    center = state.body_q.numpy()[:, :3].mean(axis=0)
    yaw, pitch = -135.0, -30.0
    front = np.array([
        np.cos(np.radians(yaw)) * np.cos(np.radians(pitch)),
        np.sin(np.radians(yaw)) * np.cos(np.radians(pitch)),
        np.sin(np.radians(pitch)),
    ])
    viewer.set_camera(wp.vec3(*(center - cam_dist * front)), pitch, yaw)

    while viewer.is_running():
        viewer.begin_frame(0.0)
        viewer.log_state(state)
        viewer.end_frame()
    viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-view", action="store_true", help="convert only, don't open the viewer")
    group.add_argument("--view-only", action="store_true", help="skip conversion, view the existing USD")
    parser.add_argument("--cam-dist", type=float, default=0.5, help="camera distance from the hand [m]")
    args = parser.parse_args()

    usd_path = USD_PATH if args.view_only else convert()
    print("USD:", usd_path)
    if not args.no_view:
        view(usd_path, args.cam_dist)
