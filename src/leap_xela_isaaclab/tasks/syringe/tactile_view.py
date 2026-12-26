# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A window in the Newton viewer that shows what a Tactile policy feels and sees: its observations, as it gets them.

Open it with ``isaaclab play ... --viz newton_gl`` on the ``...-Tactile`` task. Everything is in one window, for one
env:

    touch        the 18 tactile pads as in a picture of the open hand, palm towards you, coloured by the policy's
                 tactile input (sensors/gel_pads/open_hand_picture.py); a switch shows the raw push in mm instead
    joints       each joint's position reading (scaled to its limits), its speed reading, and the last action
    not seen     the task's state that the policy does NOT get (plunger, grip), to compare with what it feels

These are the values after the observation noise, so the window shows exactly the numbers the policy acts on,
not the true state. In the 3D scene, every pad pixel is also drawn as a dot on the hand, coloured by how far the
syringe pushes it. Without a Newton GL window (training, ``--viz none``) the panel does nothing.

Built like the distilled student's window (robot_view.py): :class:`TactileViewPanel` keeps the latest observations
of the chosen env on the CPU and draws them from a UI callback of the Newton viewer. The touch picture is uploaded
to the GPU inside that callback, because the callback runs while the viewer's OpenGL context is current; an upload
from ``env.step()`` might not be.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
import warp as wp

from leap_xela_isaaclab.sensors.gel_pads import GelPadDeformation
from leap_xela_isaaclab.sensors.gel_pads.open_hand_picture import OpenHandPicture

from .mdp import state
from .robot_view import draw_signed_bar

# Name of the actor's observation group and of its tactile term, as tactile_env_cfg.py adds them.
POLICY_GROUP = "policy"
TACTILE_TERM = "tactile_pads"

WINDOW_TITLE = "What the tactile policy feels"
WINDOW_WIDTH_PX = 560
WINDOW_HEIGHT_PX = 1000
WINDOW_TOP_PX = 40
"""Where the window first opens: at the right edge, clear of the sidebar (left). After that, ImGui remembers where
you moved it (in imgui.ini)."""

TOUCH_PICTURE_DISPLAY_WIDTH_PX = 420
"""Width the touch picture is drawn at in the window; its height follows the hand's proportions."""

PAD_GROUPS = {
    "thumb": ("th_",),
    "grip fingers": ("if_", "mf_", "rf_"),
    "palm": ("palm_",),
}
"""Pads counted together under "touched pixels", by the start of their names."""

TOUCHED_THRESHOLD = 0.1
"""A pixel of the policy's input (0-1) counts as touched above this, well above the noise (std 0.01)."""

PICTURE_BACKGROUND = (0.22, 0.22, 0.25)
"""Everything in the touch picture that is not a pad; grey, so the untouched pads (black) stand out from it."""

UNTOUCHED_DOT_RADIUS = 0.0004
"""Radius of an untouched pixel's dot on the hand [m]: small, so the pads show without hiding the hand."""

TOUCHED_DOT_RADIUS = 0.0012
"""Radius of a touched pixel's dot [m]."""

DOT_LIFT = 0.0005
"""Dots are drawn this far out of the surface, against the pixel's ray [m], so the hand's own mesh does not hide
them where the visual mesh and the collision surface (on which the pixels lie) differ slightly."""

DOTS_NAME = "tactile_view/pad_pixels"


class TactileViewPanel:
    """Shows one env's Tactile-policy observations in the Newton GL viewer, once one is open."""

    def __init__(self, env):
        """Args:
        env: the manager-based env whose observations are shown. Its ``policy`` group must hold the concatenated
            terms joint_pos, joint_vel, last_action and tactile_pads, as in tactile_env_cfg.py.
        """
        self._env = env
        self._viewer = None
        self._image_uploader = None
        self.shown_env_index = 0
        self._robot = env.scene["robot"]
        self._joint_names = self._robot.joint_names

        # Where each term sits in the concatenated policy vector: {term name: slice}.
        self._term_slices = {}
        term_start = 0
        manager = env.observation_manager
        term_names = manager.active_terms[POLICY_GROUP]
        term_shapes = manager.group_obs_term_dim[POLICY_GROUP]
        for term_name, term_shape in zip(term_names, term_shapes, strict=True):
            self._term_slices[term_name] = slice(term_start, term_start + term_shape[0])
            term_start += term_shape[0]
        if TACTILE_TERM not in self._term_slices:
            raise ValueError(
                f"The observation group '{POLICY_GROUP}' has no term '{TACTILE_TERM}': it has {term_names}. "
                "TactileViewPanel needs a Tactile task."
            )

        # The tactile term object (it holds the pads and the latest full-resolution push) and its pooling.
        term_cfg = manager._group_obs_term_cfgs[POLICY_GROUP][term_names.index(TACTILE_TERM)]
        self._gel_term: GelPadDeformation = term_cfg.func
        self._pool_size: int = term_cfg.params.get("pool_size", 1)
        self._pixel_valid = self._gel_term.pixel_valid.cpu().numpy()
        self._hand_picture = OpenHandPicture(self._gel_term.pads, pool_size=self._pool_size)
        self._touch_colours = matplotlib.colormaps["inferno"]

        # Switches, changed from the window.
        self.show_dots_on_hand = True
        self.show_untouched_dots = True
        self.show_raw_push = False
        self.push_colour_scale_mm = 0.5

        # The latest readings of the shown env, as numpy arrays and numbers (None until the first step).
        self._joint_readings: dict[str, np.ndarray] | None = None
        self._touch_picture: np.ndarray | None = None
        self._touched_pixels: dict[str, int] = {}
        self._plunger_out_mm = 0.0
        self._num_fingers_gripping = 0

    ########
    # Step #
    ########

    def show(self, observations: dict[str, torch.Tensor]) -> None:
        """Keep the shown env's observations from this step for the next frame the viewer draws.

        Args:
            observations: the observation groups ``env.step()`` returned, each of shape (num_envs, ...).
        """
        if self._viewer is None and not self._attach_to_viewer():
            return
        # The slider can be moved past the last env only if num_envs changed; keep it in range anyway.
        self.shown_env_index = min(self.shown_env_index, self._env.num_envs - 1)

        # The policy acts on exactly these values: they are the observations after noise.
        policy_vector = observations[POLICY_GROUP][self.shown_env_index].detach().cpu().numpy()
        self._joint_readings = {
            name: policy_vector[self._term_slices[name]] for name in ("joint_pos", "joint_vel", "last_action")
        }
        tactile_input = policy_vector[self._term_slices[TACTILE_TERM]]
        push_mm = self._gel_term.last_deformation[self.shown_env_index].cpu().numpy()

        self._touch_picture = self._paint_touch_picture(tactile_input, push_mm)
        self._count_touched_pixels(tactile_input)
        self._read_hidden_state()
        self._draw_dots_on_hand(push_mm)

    def _paint_touch_picture(self, tactile_input: np.ndarray, push_mm: np.ndarray) -> np.ndarray:
        """The open-hand picture of the pads, coloured by the policy's input or by the raw push, uint8 (h, w, 3)."""
        # The raw push is at full resolution and in mm; the policy's input is pooled and already 0 to 1.
        if self.show_raw_push:
            shown_pool_size, shown_values = 1, push_mm / self.push_colour_scale_mm
        else:
            shown_pool_size, shown_values = self._pool_size, tactile_input
        pixel_colours = self._touch_colours(np.clip(shown_values, 0.0, 1.0))
        return self._hand_picture.paint(pixel_colours, shown_pool_size, PICTURE_BACKGROUND)

    def _count_touched_pixels(self, tactile_input: np.ndarray) -> None:
        """How many of the policy's tactile pixels read a touch, per part of the hand."""
        touched_per_pad = {}
        first_pixel = 0
        for pad in self._gel_term.pads:
            num_pixels = (pad.rows // self._pool_size) * (pad.columns // self._pool_size)
            pad_input = tactile_input[first_pixel : first_pixel + num_pixels]
            touched_per_pad[pad.name] = int((pad_input > TOUCHED_THRESHOLD).sum())
            first_pixel += num_pixels
        self._touched_pixels = {
            group_name: sum(count for name, count in touched_per_pad.items() if name.startswith(name_starts))
            for group_name, name_starts in PAD_GROUPS.items()
        }

    def _read_hidden_state(self) -> None:
        """The task's state that the policy does not see: plunger extension and fingers gripping the barrel."""
        self._plunger_out_mm = 1000.0 * float(state.extension(self._env)[self.shown_env_index])
        gripping = state.pressing_forces(self._env)[self.shown_env_index] > state.MIN_PRESSING_FORCE
        self._num_fingers_gripping = int(gripping.sum())

    def _draw_dots_on_hand(self, push_mm: np.ndarray) -> None:
        """Every valid pad pixel as a dot on the hand in the 3D scene, coloured and sized by the push it feels."""
        if not self.show_dots_on_hand:
            self._viewer.log_points(DOTS_NAME, None)
            return
        pixel_points_w, pixel_rays_w = self._gel_term._pixels_in_world(self._robot)
        points = pixel_points_w[self.shown_env_index] - DOT_LIFT * pixel_rays_w[self.shown_env_index]

        # The viewer shifts every world by its own offset when it shows several side by side; the dots must follow.
        world_offsets = self._viewer.world_offsets
        if world_offsets is not None and len(world_offsets) > self.shown_env_index:
            offset = world_offsets.numpy()[self.shown_env_index]
            points = points + torch.as_tensor(offset, device=points.device)

        touched = push_mm > 0.0
        shown = self._pixel_valid & (touched | self.show_untouched_dots)
        points = points.cpu().numpy()[shown]
        colours = self._touch_colours(np.clip(push_mm[shown] / self.push_colour_scale_mm, 0.0, 1.0))[:, :3]
        radii = np.where(touched[shown], TOUCHED_DOT_RADIUS, UNTOUCHED_DOT_RADIUS)

        device = self._viewer.device
        self._viewer.log_points(
            DOTS_NAME,
            wp.array(points, dtype=wp.vec3, device=device),
            radii=wp.array(radii.astype(np.float32), dtype=wp.float32, device=device),
            colors=wp.array(colours.astype(np.float32), dtype=wp.vec3, device=device),
        )

    def _attach_to_viewer(self) -> bool:
        """Find an open Newton GL viewer and add the window to it. Returns whether one was found."""
        for visualizer in self._env.sim.visualizers:
            # Isaac Lab's Newton visualizer has no public accessor for its viewer window.
            viewer = getattr(visualizer, "_viewer", None)
            # Only the GL viewer draws a UI; the RTX one and a headless viewer have no ``gui``.
            if viewer is None or getattr(viewer, "gui", None) is None or not hasattr(viewer, "_image_logger"):
                continue

            # A separate uploader from the viewer's own: the viewer shows only one of its logged images at a
            # time, and Isaac Lab's "Streaming View" panel uses that slot.
            from newton._src.viewer.gl.image_logger import ImageLogger

            self._image_uploader = ImageLogger(device=viewer.device)
            # "free": drawn every frame as a window of its own, not inside the sidebar.
            viewer.register_ui_callback(self._draw, position="free")
            self._viewer = viewer
            return True
        return False

    ##########
    # Window #
    ##########

    def _draw(self, imgui) -> None:
        """Draw the window. Called by the viewer once per frame, with the viewer's ImGui module."""
        screen_width = imgui.get_main_viewport().work_size.x
        first_position = imgui.ImVec2(screen_width - WINDOW_WIDTH_PX - 10, WINDOW_TOP_PX)
        imgui.set_next_window_pos(first_position, imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX), imgui.Cond_.first_use_ever)
        expanded, _ = imgui.begin(WINDOW_TITLE)
        try:
            if expanded:
                self._draw_env_picker(imgui)
                if self._joint_readings is None:
                    imgui.text_disabled("waiting for the first step...")
                    return
                self._draw_touch(imgui)
                self._draw_joint_table(imgui)
                self._draw_hidden_state(imgui)
        finally:
            imgui.end()

    def _draw_env_picker(self, imgui) -> None:
        """A slider choosing which env's observations are shown."""
        last_env_index = self._env.num_envs - 1
        _, self.shown_env_index = imgui.slider_int("env", self.shown_env_index, 0, last_env_index)
        imgui.text_disabled("Observations after noise: the numbers the policy acts on.")
        imgui.separator()

    def _draw_touch(self, imgui) -> None:
        """The touch picture, its legend, the touched-pixel counts and the switches for the touch display."""
        imgui.set_next_item_open(True, imgui.Cond_.first_use_ever)
        if not imgui.collapsing_header("Touch"):
            return

        # The picture.
        self._image_uploader.log(WINDOW_TITLE, self._touch_picture)
        texture_id = self._image_uploader._images[WINDOW_TITLE].tex_id
        picture_height, picture_width = self._touch_picture.shape[:2]
        display_height = TOUCH_PICTURE_DISPLAY_WIDTH_PX * picture_height / picture_width
        imgui.image(imgui.ImTextureRef(texture_id), imgui.ImVec2(TOUCH_PICTURE_DISPLAY_WIDTH_PX, display_height))

        # What the picture shows, in lines short enough for the window's first width.
        if self.show_raw_push:
            imgui.text_disabled(f"raw push: black = none, yellow = {self.push_colour_scale_mm:.2f} mm")
            imgui.text_disabled("(full resolution, before pooling and noise)")
        else:
            imgui.text_disabled("the policy's tactile input: black = 0, yellow = 1")
            imgui.text_disabled("(2x2 max-pooled, tanh-squashed, noisy)")
        imgui.text_disabled("palm towards you, fingers up: index, middle, ring")
        imgui.text_disabled("left to right, the palm below, the thumb on the right")
        imgui.text_disabled("(the thumb turned, th_axl at 90 deg, to face you)")

        # How much each part of the hand feels.
        counts = ", ".join(f"{group_name} {count}" for group_name, count in self._touched_pixels.items())
        imgui.text(f"touched pixels: {counts}")

        # Switches.
        _, self.show_raw_push = imgui.checkbox("raw push instead of the policy's input", self.show_raw_push)
        _, self.push_colour_scale_mm = imgui.slider_float(
            "raw push for yellow", self.push_colour_scale_mm, 0.05, 1.0, "%.2f mm"
        )
        _, self.show_dots_on_hand = imgui.checkbox("pad pixels as dots on the hand", self.show_dots_on_hand)
        _, self.show_untouched_dots = imgui.checkbox("  also untouched pixels", self.show_untouched_dots)
        imgui.separator()

    def _draw_joint_table(self, imgui) -> None:
        """One row per joint: position reading, speed reading, last action."""
        imgui.set_next_item_open(True, imgui.Cond_.first_use_ever)
        if not imgui.collapsing_header("Joints"):
            return
        imgui.text_disabled("position: -1 = lower limit, +1 = upper limit")
        imgui.text_disabled("speed: 0.2 x rad/s.  last action: -1 to +1, the target it sent")
        if not imgui.begin_table("tactile_policy_joints", 4, imgui.TableFlags_.row_bg.value):
            return
        try:
            for column_name in ("joint", "position", "speed", "last action"):
                imgui.table_setup_column(column_name)
            imgui.table_headers_row()

            positions = self._joint_readings["joint_pos"]
            speeds = self._joint_readings["joint_vel"]
            actions = self._joint_readings["last_action"]
            for joint_index, joint_name in enumerate(self._joint_names):
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.text(joint_name)
                imgui.table_next_column()
                draw_signed_bar(imgui, positions[joint_index])
                imgui.table_next_column()
                imgui.text(f"{speeds[joint_index]:+.2f}")
                imgui.table_next_column()
                draw_signed_bar(imgui, actions[joint_index])
        finally:
            imgui.end_table()
        imgui.separator()

    def _draw_hidden_state(self, imgui) -> None:
        """The task's state that the policy does not get, to compare with what it feels."""
        imgui.set_next_item_open(True, imgui.Cond_.first_use_ever)
        if not imgui.collapsing_header("Not seen by the policy"):
            return
        imgui.text(f"plunger out: {self._plunger_out_mm:5.1f} mm")
        imgui.text(f"fingers gripping the barrel: {self._num_fingers_gripping} of 3")
