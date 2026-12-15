"""Draw one picture for each of these functions in ``mdp/state.py``: ``extension``, ``barrel_direction``,
``point_on_barrel``, ``pad_position`` and ``tip_positions``. The PNGs are saved next to this script.

The syringe and the hand are rendered from their MuJoCo models (``cyringe_model/cyringe.xml`` and
``leapXELA_model/leapXela_generated_mjx_CoACD.xml`` at the repository root). They have the same frames as the
Isaac Lab assets, which are built from them. For the syringe: the housing's origin is the needle tip, and its +z
axis runs along the barrel towards the plunger. Arrows and labels are drawn on top by matplotlib. For that, the
script projects 3D world points into the image itself, because MuJoCo's own arrow geoms render at about half the
length asked for.

Run from anywhere, in the Isaac Lab venv (it needs only mujoco, numpy and matplotlib, not Isaac Sim):

    python draw_state_pictures.py
"""

import os
from pathlib import Path

# Render without a window. Must be set before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent
# This file is at <repo>/src/leap_xela_isaaclab/tasks/syringe/mdp/doc/state/, so the repository is 7 levels up.
REPO_ROOT = Path(__file__).resolve().parents[7]
SYRINGE_MODEL_PATH = REPO_ROOT / "cyringe_model" / "cyringe.xml"
HAND_MODEL_PATH = REPO_ROOT / "leapXELA_model" / "leapXela_generated_mjx_CoACD.xml"  # MJCF in assets/leap_xela.py

IMAGE_WIDTH_PX = 1200
IMAGE_HEIGHT_PX = 720

# Same numbers as assets/syringe.py, measured from the meshes [m]. Not imported from there, because importing
# that module pulls in Isaac Lab, which this script does not need.
BARREL_START = 0.020
FLANGE_END = 0.221
MAX_EXTENSION = 0.15

# Copy of FINGERTIP_SITES in assets/leap_xela.py, for the same reason: tip name -> (body it rides on, offset from
# that body's origin to the centre of the fingertip pad, in the body's own frame [m]).
FINGERTIP_SITES = {
    "th_tip": ("th_ds", (-0.004, -0.067, 0.0145)),
    "if_tip": ("if_ds", (-0.004, -0.062, 0.015)),
    "mf_tip": ("mf_ds", (-0.004, -0.062, 0.015)),
    "rf_tip": ("rf_ds", (-0.004, -0.062, 0.015)),
}

# A tilted pose used by the two 3D pictures, the way the syringe might lie in the hand.
TILTED_NEEDLE_TIP = np.array([0.0, 0.0, 0.05])
TILTED_EULER_XYZ = np.array([0.5, -1.0, 0.3])  # radians, rotations about x then y then z
TILTED_CAMERA = dict(lookat=[-0.10, -0.03, 0.11], distance=0.42, azimuth_deg=130, elevation_deg=-15)

# View of the hand for tip_positions, and where each fingertip's label goes relative to its dot [pixels].
HAND_CAMERA = dict(lookat=[0.13, -0.01, 0.0], distance=0.42, azimuth_deg=-90, elevation_deg=-50)
HAND_LABEL_OFFSETS_PX = {"th_tip": (-20, 40), "if_tip": (-20, -15), "mf_tip": (-20, 0), "rf_tip": (-20, 0)}

ARROW_YELLOW = "#ffd000"
PAD_PINK = "#ff2a6d"


# ----------------------------------------------------------------------------------------------------------------
# Posing and rendering the syringe
# ----------------------------------------------------------------------------------------------------------------


def load_model(model_path: Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a model and make the offscreen buffer big enough for our images (the default is 640x480)."""
    if not model_path.is_file():
        raise FileNotFoundError(f"MuJoCo model not found at {model_path}; this script expects the repository layout.")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.vis.global_.offwidth = IMAGE_WIDTH_PX
    model.vis.global_.offheight = IMAGE_HEIGHT_PX
    return model, mujoco.MjData(model)


def pose_syringe(model, data, needle_tip_world: np.ndarray, housing_quat_wxyz: np.ndarray, extension: float):
    """Place the housing in the world and pull the plunger out by ``extension`` [m], then update positions.

    The plunger joint ``squeeze`` is 0 when fully in and negative when out, so it is set to minus the extension.
    This is the same sign flip that ``state.extension`` undoes.
    """
    data.qpos[0:3] = needle_tip_world
    data.qpos[3:7] = housing_quat_wxyz
    data.qpos[model.joint("squeeze").qposadr[0]] = -extension
    mujoco.mj_forward(model, data)


def tilted_housing_quat() -> np.ndarray:
    """Orientation (w, x, y, z) of the tilted pose."""
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, TILTED_EULER_XYZ, "xyz")
    return quat


def side_on_housing_quat() -> np.ndarray:
    """Orientation (w, x, y, z) that lays the barrel along world +x: a 90 degree turn about world y."""
    return np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])


def make_camera(lookat, distance, azimuth_deg, elevation_deg) -> mujoco.MjvCamera:
    """A free camera aimed at ``lookat`` [m], from ``distance`` [m] away, angles in degrees."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat
    camera.distance = distance
    camera.azimuth = azimuth_deg
    camera.elevation = elevation_deg
    return camera


def render(model, data, camera, see_through: bool) -> np.ndarray:
    """Render the model's visual meshes, shape (height, width, 3).

    With ``see_through`` the meshes are drawn faint, so lines drawn along the centre line stay visible.
    """
    renderer = mujoco.Renderer(model, IMAGE_HEIGHT_PX, IMAGE_WIDTH_PX)

    # Show only the visual meshes (group 2), not the green collision cylinders (group 3).
    options = mujoco.MjvOption()
    options.geomgroup[:] = [1, 1, 1, 0, 0, 0]

    original_colours = model.mat_rgba.copy()
    if see_through:
        model.mat_rgba[:, 3] = 0.35
    renderer.update_scene(data, camera, options)
    image = renderer.render()
    model.mat_rgba[:] = original_colours

    renderer.close()
    return image


def camera_axes(camera: mujoco.MjvCamera) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Position, forward, right and up unit vectors of MuJoCo's free camera, all in world coordinates.

    The free camera sits ``distance`` behind ``lookat``, looking along (cos el cos az, cos el sin az, sin el),
    with world +z as up.
    """
    azimuth = np.radians(camera.azimuth)
    elevation = np.radians(camera.elevation)
    forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    position = np.array(camera.lookat) - camera.distance * forward
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return position, forward, right, up


def project_to_pixels(model, camera: mujoco.MjvCamera, points_world: np.ndarray) -> np.ndarray:
    """Pixel coordinates (column, row) of world points as the free camera sees them, shape (num_points, 2).

    A perspective image of vertical field of view ``fovy`` maps a point at (right, up, depth) in camera axes to
    column = width/2 + (right / depth) * focal, row = height/2 - (up / depth) * focal,
    where focal = (height / 2) / tan(fovy / 2) is the focal length in pixels.
    """
    camera_position, forward, right, up = camera_axes(camera)
    offsets = np.atleast_2d(points_world) - camera_position
    depth = offsets @ forward
    focal_px = (IMAGE_HEIGHT_PX / 2) / np.tan(np.radians(model.vis.global_.fovy) / 2)
    columns = IMAGE_WIDTH_PX / 2 + (offsets @ right) / depth * focal_px
    rows = IMAGE_HEIGHT_PX / 2 - (offsets @ up) / depth * focal_px
    return np.stack([columns, rows], axis=1)


# ----------------------------------------------------------------------------------------------------------------
# Drawing on top of the render
# ----------------------------------------------------------------------------------------------------------------


def draw_arrow(axes, start_px, end_px, colour, label=None, label_offset_px=(0, 0), width=2.5):
    """Arrow between two pixel positions, with an optional label placed near its middle."""
    axes.annotate("", xy=end_px, xytext=start_px, arrowprops=dict(arrowstyle="-|>", color=colour, lw=width,
                                                                   mutation_scale=22))
    if label:
        middle = (np.asarray(start_px) + np.asarray(end_px)) / 2 + np.asarray(label_offset_px)
        axes.text(*middle, label, color=colour, fontsize=12, weight="bold", ha="center", va="center")


def draw_world_axes(axes, model, camera, length_m=0.04):
    """The world x (red), y (green), z (blue) axes, for reference in the 3D pictures.

    Drawn in the bottom-left of the view, which the tilted syringe leaves empty: the marker's origin is the
    point the camera looks at, moved left and down in the camera's own right/up directions.
    """
    _, _, camera_right, camera_up = camera_axes(camera)
    origin_world = np.array(camera.lookat) - 0.13 * camera_right - 0.09 * camera_up
    origin_px = project_to_pixels(model, camera, origin_world)[0]
    for axis_index, (name, colour) in enumerate([("x", "#ff5050"), ("y", "#40e040"), ("z", "#6080ff")]):
        tip_world = origin_world + length_m * np.eye(3)[axis_index]
        tip_px = project_to_pixels(model, camera, tip_world)[0]
        draw_arrow(axes, origin_px, tip_px, colour, width=2)
        axes.text(*(tip_px + (tip_px - origin_px) * 0.25), f"world {name}", color=colour, fontsize=10,
                  ha="center", va="center")


def draw_dot(axes, position_px, colour, label=None, label_offset_px=(12, -12), alignment="left"):
    axes.plot(*position_px, "o", color=colour, markersize=9, markeredgecolor="white", markeredgewidth=1)
    if label:
        axes.text(position_px[0] + label_offset_px[0], position_px[1] + label_offset_px[1], label, color=colour,
                  fontsize=11, ha=alignment, va="center")


def new_figure(image, title, caption):
    """Figure showing ``image`` with a title above and a monospace caption below."""
    figure, axes = plt.subplots(figsize=(12, 9))
    axes.imshow(image)
    axes.set_xlim(0, IMAGE_WIDTH_PX)
    axes.set_ylim(IMAGE_HEIGHT_PX, 0)
    axes.axis("off")
    axes.set_title(title, fontsize=15, family="monospace")
    figure.text(0.03, 0.03, caption, family="monospace", fontsize=10.5, va="bottom")
    figure.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.2)
    return figure, axes


def pad_distance_when_pushed_in(model, data) -> float:
    """Distance from the needle tip to the thumb pad at extension 0 [m], read from the model's ``touch_here`` site.

    This is ``PAD_WHEN_PUSHED_IN`` in assets/syringe.py, so the pictures check that constant against the model.
    """
    pose_syringe(model, data, np.zeros(3), np.array([1.0, 0, 0, 0]), extension=0.0)
    return float(data.site("touch_here").xpos[2])


# ----------------------------------------------------------------------------------------------------------------
# The pictures
# ----------------------------------------------------------------------------------------------------------------


def draw_extension(model, data, pad_when_pushed_in: float) -> plt.Figure:
    """Side view of the syringe at three extensions, with the extension drawn as a dimension each time.

    Each pose is rendered on its own and the three renders are stacked, so they share one length scale.
    """
    extensions = [0.0, 0.07, MAX_EXTENSION]
    camera = make_camera(lookat=[0.17, 0, 0], distance=0.55, azimuth_deg=90, elevation_deg=0)

    # Crop each render to a strip around the barrel so the three fit in one picture.
    strip_half_height_px = 110
    strips = []
    for extension in extensions:
        pose_syringe(model, data, np.zeros(3), side_on_housing_quat(), extension)
        image = render(model, data, camera, see_through=False)
        centre_row = IMAGE_HEIGHT_PX // 2
        strips.append(image[centre_row - strip_half_height_px: centre_row + strip_half_height_px])

    figure, all_axes = plt.subplots(len(extensions), 1, figsize=(12, 9))
    for axes, extension, strip in zip(all_axes, extensions, strips):
        axes.imshow(strip)
        axes.axis("off")
        row_offset = IMAGE_HEIGHT_PX // 2 - strip_half_height_px

        # Where the pad would be if pushed in, and where it is now, both on the centre line.
        needle_px, pushed_in_px, pad_now_px = project_to_pixels(model, camera, np.array([
            [0.0, 0, 0], [pad_when_pushed_in, 0, 0], [pad_when_pushed_in + extension, 0, 0]]))
        dimension_row = 30
        axes.axvline(pushed_in_px[0], color="white", ls="--", lw=1)
        axes.axvline(pad_now_px[0], color=PAD_PINK, ls="--", lw=1)
        if extension > 0:
            axes.annotate("", xy=(pad_now_px[0], dimension_row), xytext=(pushed_in_px[0], dimension_row),
                          arrowprops=dict(arrowstyle="<->", color=ARROW_YELLOW, lw=2))
        axes.text(pad_now_px[0] + 10, dimension_row, f"extension = {extension:.2f} m", color=ARROW_YELLOW,
                  fontsize=12, weight="bold", va="center")
        # "+ 0.0" turns -0.0 into 0.0, so the first panel does not print "-0.00".
        squeeze_text = f"joint 'squeeze' = {-extension + 0.0:+.2f} m"
        axes.text(needle_px[0], 2 * strip_half_height_px - 20, squeeze_text, color="white", fontsize=11)
        axes.plot(needle_px[0], needle_px[1] - row_offset, "o", color="white", markersize=6)

    figure.suptitle("extension(env) = -joint 'squeeze'   [m, shape (num_envs,)]", fontsize=15, family="monospace")
    caption = (
        "How far the plunger sticks out of the barrel. 0 = pushed fully in, 0.15 = the joint's limit.\n"
        "The joint 'squeeze' is NEGATIVE when the plunger is out, so extension() flips the sign.\n"
        "White dashed line: where the thumb pad is at extension 0 (PAD_WHEN_PUSHED_IN from the needle tip).\n"
        "Pink dashed line: where the thumb pad is now. The gap between them is the extension.\n"
        "White dot (left): the needle tip, the housing's origin."
    )
    figure.text(0.03, 0.02, caption, family="monospace", fontsize=10.5, va="bottom")
    figure.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.17, hspace=0.05)
    return figure


def draw_barrel_direction(model, data, pad_when_pushed_in: float) -> plt.Figure:
    """The syringe tilted in the world, with barrel_direction drawn from the needle tip."""
    extension = 0.06
    housing_quat = tilted_housing_quat()
    pose_syringe(model, data, TILTED_NEEDLE_TIP, housing_quat, extension)

    # What state.barrel_direction computes: the housing's own +z axis, rotated into world coordinates.
    barrel_direction = np.zeros(3)
    mujoco.mju_rotVecQuat(barrel_direction, np.array([0.0, 0.0, 1.0]), housing_quat)

    camera = make_camera(**TILTED_CAMERA)
    image = render(model, data, camera, see_through=True)
    title = "barrel_direction(env) = rotate (0, 0, 1) by the housing's orientation"
    caption = (
        "A unit vector along the barrel's centre line, pointing from the needle towards the plunger,\n"
        "in WORLD coordinates. Shape (num_envs, 3).\n"
        "In the housing's own frame it is always (0, 0, 1). The function rotates that by the housing's\n"
        "world orientation (root_link_quat_w), so it follows the syringe however the hand turns it.\n"
        f"In this pose: barrel_direction = ({barrel_direction[0]:.2f}, {barrel_direction[1]:.2f}, "
        f"{barrel_direction[2]:.2f}). Its length is 1; the arrow is drawn 0.30 m long only to fit the syringe."
    )
    figure, axes = new_figure(image, title, caption)

    # The arrow is drawn 0.30 m long so that it runs the length of the syringe; its true length is 1.
    drawn_length_m = 0.30
    needle_px, arrow_tip_px = project_to_pixels(model, camera, np.array([
        TILTED_NEEDLE_TIP, TILTED_NEEDLE_TIP + drawn_length_m * barrel_direction]))
    draw_arrow(axes, needle_px, arrow_tip_px, ARROW_YELLOW, width=3.5)
    axes.text(*(arrow_tip_px + (-20, -30)), "barrel_direction\n= housing z", color=ARROW_YELLOW, fontsize=13,
              weight="bold", ha="center", va="bottom")
    draw_dot(axes, needle_px, "white", "needle tip = housing origin\n(root_link_pos_w)", label_offset_px=(16, 30))

    # The housing's x and y axes, drawn small at the needle tip, so you can see the frame that z belongs to.
    for local_axis_index, (name, colour) in enumerate([("x", "#ff9090"), ("y", "#90ff90")]):
        local_axis = np.eye(3)[local_axis_index]
        axis_in_world = np.zeros(3)
        mujoco.mju_rotVecQuat(axis_in_world, local_axis, housing_quat)
        axis_tip_px = project_to_pixels(model, camera, TILTED_NEEDLE_TIP + 0.05 * axis_in_world)[0]
        draw_arrow(axes, needle_px, axis_tip_px, colour, width=1.5)
        axes.text(*(axis_tip_px + (axis_tip_px - needle_px) * 0.6), f"housing {name}", color=colour, fontsize=10,
                  ha="center", va="center")

    draw_world_axes(axes, model, camera)
    return figure


def draw_point_on_barrel(model, data, pad_when_pushed_in: float) -> plt.Figure:
    """The tilted syringe with several points along its centre line, each labelled with its distance."""
    extension = 0.06
    housing_quat = tilted_housing_quat()
    pose_syringe(model, data, TILTED_NEEDLE_TIP, housing_quat, extension)
    barrel_direction = np.zeros(3)
    mujoco.mju_rotVecQuat(barrel_direction, np.array([0.0, 0.0, 1.0]), housing_quat)

    camera = make_camera(**TILTED_CAMERA)
    image = render(model, data, camera, see_through=True)
    title = "point_on_barrel(env, d) = needle tip + d * barrel_direction"
    caption = (
        "A point on the barrel's centre line, d metres from the needle tip towards the plunger, in world\n"
        "coordinates. Shape (num_envs, 3). d is one number for all envs, or a (num_envs, 1) tensor when each\n"
        "env needs its own distance, as pad_position does: d = PAD_WHEN_PUSHED_IN + extension.\n"
        f"Here the plunger is out by {extension:.2f} m, so the pad is at d = {pad_when_pushed_in:.4f} + "
        f"{extension:.2f} = {pad_when_pushed_in + extension:.4f} m.\n"
        "Points are on the centre line, i.e. INSIDE the barrel, not on its surface (radius 0.022 m)."
    )
    figure, axes = new_figure(image, title, caption)

    # The centre line from the needle tip to the pad.
    pad_distance = pad_when_pushed_in + extension
    needle_px, pad_px = project_to_pixels(model, camera, np.array([
        TILTED_NEEDLE_TIP, TILTED_NEEDLE_TIP + pad_distance * barrel_direction]))
    axes.plot([needle_px[0], pad_px[0]], [needle_px[1], pad_px[1]], color=ARROW_YELLOW, lw=1.5, ls="--")

    named_distances = [
        ("d = 0 (needle tip)", 0.0, "white"),
        (f"d = BARREL_START = {BARREL_START:.3f}", BARREL_START, ARROW_YELLOW),
        ("d = 0.120", 0.120, ARROW_YELLOW),
        (f"d = FLANGE_END = {FLANGE_END:.3f}", FLANGE_END, ARROW_YELLOW),
        (f"d = PAD_WHEN_PUSHED_IN + extension\n  = {pad_distance:.4f}  (pad_position)", pad_distance, PAD_PINK),
    ]

    # The points, each at its distance along the line. The labels go in one column to the right, evenly spaced
    # and joined to their dots by thin lines, because the dots near the plunger are too close for labels beside them.
    label_column_px = 830
    first_label_row_px, label_spacing_px = 140, 95
    for point_index, (label, distance, colour) in enumerate(reversed(named_distances)):
        point_world = TILTED_NEEDLE_TIP + distance * barrel_direction
        point_px = project_to_pixels(model, camera, point_world)[0]
        label_px = np.array([label_column_px, first_label_row_px + point_index * label_spacing_px])
        axes.plot([point_px[0], label_px[0] - 8], [point_px[1], label_px[1]], color=colour, lw=0.8, alpha=0.7)
        draw_dot(axes, point_px, colour)
        axes.text(*label_px, label, color=colour, fontsize=11.5, ha="left", va="center")

    draw_world_axes(axes, model, camera)
    return figure


def draw_pad_position(model, data, pad_when_pushed_in: float) -> plt.Figure:
    """Side view of the syringe with the plunger out, showing the two lengths that add up to the pad's distance."""
    extension = 0.07
    pose_syringe(model, data, np.zeros(3), side_on_housing_quat(), extension)
    camera = make_camera(lookat=[0.16, 0, 0], distance=0.45, azimuth_deg=90, elevation_deg=0)
    image = render(model, data, camera, see_through=False)

    title = "pad_position(env) = point_on_barrel(env, PAD_WHEN_PUSHED_IN + extension)"
    caption = (
        "Centre of the disc at the end of the plunger, where the thumb pushes, in world coordinates.\n"
        "Shape (num_envs, 3). Its distance from the needle tip is the fixed PAD_WHEN_PUSHED_IN plus the\n"
        "current extension, and point_on_barrel turns that distance into a world point along barrel_direction.\n"
        "extension is a (num_envs,) tensor, so pad_position unsqueezes it to (num_envs, 1): each env's\n"
        "distance then multiplies its own barrel_direction row.\n"
        "The point is on the centre line, on the outer face of the disc: this is where the thumb tip should be."
    )
    figure, axes = new_figure(image, title, caption)

    # The two lengths, as dimension lines above the syringe, and the pad itself.
    needle_px, pushed_in_px, pad_px = project_to_pixels(model, camera, np.array([
        [0.0, 0, 0], [pad_when_pushed_in, 0, 0], [pad_when_pushed_in + extension, 0, 0]]))
    dimension_row_px = needle_px[1] - 150
    for x_px in (needle_px[0], pushed_in_px[0], pad_px[0]):
        axes.plot([x_px, x_px], [dimension_row_px - 15, needle_px[1]], color="white", lw=0.8, ls="--")
    axes.annotate("", xy=(pushed_in_px[0], dimension_row_px), xytext=(needle_px[0], dimension_row_px),
                  arrowprops=dict(arrowstyle="<->", color="white", lw=2))
    axes.text((needle_px[0] + pushed_in_px[0]) / 2, dimension_row_px - 15,
              f"PAD_WHEN_PUSHED_IN = {pad_when_pushed_in:.4f} m", color="white", fontsize=12, ha="center")
    axes.annotate("", xy=(pad_px[0], dimension_row_px), xytext=(pushed_in_px[0], dimension_row_px),
                  arrowprops=dict(arrowstyle="<->", color=ARROW_YELLOW, lw=2))
    axes.text((pushed_in_px[0] + pad_px[0]) / 2, dimension_row_px - 15, f"extension\n= {extension:.2f} m",
              color=ARROW_YELLOW, fontsize=12, ha="center", weight="bold")

    draw_dot(axes, needle_px, "white", "needle tip", label_offset_px=(0, 40), alignment="center")
    draw_dot(axes, pad_px, PAD_PINK, f"pad_position\n(d = {pad_when_pushed_in + extension:.4f} m)",
             label_offset_px=(0, 70), alignment="center")
    return figure


def pose_hand(model, data):
    """Curl the hand a little, so each fingertip pad faces the camera's side of the hand, and update positions."""
    data.qpos[:] = 0.0
    for joint_name in ("if_mcp", "mf_mcp", "rf_mcp", "if_pip", "mf_pip", "rf_pip", "if_dip", "mf_dip", "rf_dip"):
        data.joint(joint_name).qpos = 0.45
    data.joint("th_cmc").qpos = 0.9
    data.joint("th_mcp").qpos = 0.4
    mujoco.mj_forward(model, data)


def fingertip_body_origin_and_pad(data, tip_name: str) -> tuple[np.ndarray, np.ndarray]:
    """World position of the tip's body origin and of its pad centre [m], computed the way tip_positions does."""
    body_name, offset_in_body = FINGERTIP_SITES[tip_name]
    body = data.body(body_name)
    body_rotation = body.xmat.reshape(3, 3)  # columns are the body's x, y, z axes in world coordinates
    pad_centre = body.xpos + body_rotation @ np.array(offset_in_body)
    return body.xpos.copy(), pad_centre


def draw_tip_positions(hand_model, hand_data) -> plt.Figure:
    """The hand with, for each fingertip, the body origin, the offset arrow and the resulting pad centre."""
    pose_hand(hand_model, hand_data)
    camera = make_camera(**HAND_CAMERA)
    image = render(hand_model, hand_data, camera, see_through=False)

    title = "tip_positions(env, tip_names) = body origin + rotate(offset) by body orientation"
    caption = (
        "Centre of each named fingertip's pad, in world coordinates. Shape (num_envs, num_tips, 3), in the\n"
        "order of tip_names. A distal link's origin (white) is at its last knuckle, about 6 cm from the pad, so\n"
        "the function adds FINGERTIP_SITES' offset (arrow), which is fixed in the link's own frame and is\n"
        "therefore rotated by the link's world orientation first. The coloured dot is what it returns.\n"
        "Example: tip_positions(env, ('th_tip',))[:, 0] is the thumb pad alone, shape (num_envs, 3)."
    )
    figure, axes = new_figure(image, title, caption)

    tip_colours = {"th_tip": PAD_PINK, "if_tip": ARROW_YELLOW, "mf_tip": "#40e0d0", "rf_tip": "#b070ff"}
    for tip_name, colour in tip_colours.items():
        body_origin, pad_centre = fingertip_body_origin_and_pad(hand_data, tip_name)
        origin_px, pad_px = project_to_pixels(hand_model, camera, np.array([body_origin, pad_centre]))
        draw_arrow(axes, origin_px, pad_px, colour, width=2)
        draw_dot(axes, origin_px, "white")
        body_name = FINGERTIP_SITES[tip_name][0]
        label_offset = HAND_LABEL_OFFSETS_PX[tip_name]
        draw_dot(axes, pad_px, colour, f"{tip_name}\n(origin of {body_name} + offset)", label_offset_px=label_offset,
                 alignment="left" if label_offset[0] >= 0 else "right")

    draw_world_axes(axes, hand_model, camera)
    return figure


def main():
    syringe_model, syringe_data = load_model(SYRINGE_MODEL_PATH)
    hand_model, hand_data = load_model(HAND_MODEL_PATH)

    pad_when_pushed_in = pad_distance_when_pushed_in(syringe_model, syringe_data)
    print(f"thumb pad at extension 0, from the model: {pad_when_pushed_in:.4f} m (PAD_WHEN_PUSHED_IN)")

    pictures = {
        "extension.png": lambda: draw_extension(syringe_model, syringe_data, pad_when_pushed_in),
        "barrel_direction.png": lambda: draw_barrel_direction(syringe_model, syringe_data, pad_when_pushed_in),
        "point_on_barrel.png": lambda: draw_point_on_barrel(syringe_model, syringe_data, pad_when_pushed_in),
        "pad_position.png": lambda: draw_pad_position(syringe_model, syringe_data, pad_when_pushed_in),
        "tip_positions.png": lambda: draw_tip_positions(hand_model, hand_data),
    }
    for file_name, draw in pictures.items():
        figure = draw()
        figure.savefig(OUTPUT_DIR / file_name, dpi=100)
        plt.close(figure)
        print("wrote", OUTPUT_DIR / file_name)


if __name__ == "__main__":
    main()
