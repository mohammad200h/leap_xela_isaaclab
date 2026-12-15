"""Convert the syringe (cyringe_model/cyringe.xml) to USD, the format Isaac Lab spawns.

    uv run python scripts/assets/make_syringe_usd.py

This script only converts. Everything about the syringe itself (collision shapes, masses, inertia, joint) is in
cyringe.xml: change it there, then run this script again.
"""

import argparse
from pathlib import Path

import mujoco_usd_converter

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # scripts/assets/ -> project root
SYRINGE_MJCF = PROJECT_ROOT / "cyringe_model" / "cyringe.xml"
OUTPUT_DIR = PROJECT_ROOT / "src" / "leap_xela_isaaclab" / "assets" / "data" / "syringe"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mjcf", type=Path, default=SYRINGE_MJCF, help="the MuJoCo model to read")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="where to write the USD")
    args = parser.parse_args()

    # The converter names the USD after the model: <mujoco model="cyringe_model"> becomes cyringe_model.usda.
    usd_asset = mujoco_usd_converter.Converter().convert(str(args.mjcf), str(args.output_dir))
    print("wrote", usd_asset.path)
