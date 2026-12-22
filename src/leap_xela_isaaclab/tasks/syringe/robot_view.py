# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A window in the Newton viewer that shows what a distilled student sees: its observations, as it gets them.

Open it with ``isaaclab play ... --viz newton_gl`` on a ``...-Distill-...`` task. For one env it shows

    depth frames   the stacked palm-camera images of the ``student_depth`` group, oldest first (depth student only)
    joints         each joint's position reading (scaled to its limits), its speed reading, and the last action

These are the values after the observation noise, so the window shows exactly the numbers the policy acts on,
not the true state. Without a Newton GL window (training, ``--viz none``) the panel does nothing.

How it works: :class:`StudentViewPanel` keeps the latest observations of the chosen env on the CPU, and draws
them from a UI callback of the Newton viewer. The image is uploaded to the GPU inside that callback, because the
callback runs while the viewer's OpenGL context is current; an upload from ``env.step()`` might not be.
"""

from __future__ import annotations

import numpy as np
import torch

# Names of the observation groups, as distill_env_cfg.py adds them.
JOINTS_GROUP = "student"
DEPTH_GROUP = "student_depth"

WINDOW_TITLE = "What the student sees"
WINDOW_WIDTH_PX = 560
WINDOW_HEIGHT_PX = 860
WINDOW_TOP_PX = 200
"""Where the window first opens: at the right edge, below the viewer's stats box (top right), clear of the sidebar
(left). After that, ImGui remembers where you moved it (in imgui.ini)."""
DEPTH_FRAME_DISPLAY_PX = 150
"""Width and height each 64x64 depth frame is drawn at in the window."""


class StudentViewPanel:
    """Shows one env's student observations in the Newton GL viewer, once one is open."""

    def __init__(self, env):
        """Args:
        env: the manager-based env whose observations are shown. Its ``student`` group must hold the
            concatenated terms joint_pos, joint_vel and last_action, as in distill_env_cfg.py.
        """
        self._env = env
        self._viewer = None
        self._image_uploader = None
        self.shown_env_index = 0

        # Where each term sits in the concatenated student vector: {term name: slice}.
        self._joint_term_slices = {}
        term_start = 0
        manager = env.observation_manager
        term_names = manager.active_terms[JOINTS_GROUP]
        term_shapes = manager.group_obs_term_dim[JOINTS_GROUP]
        for term_name, term_shape in zip(term_names, term_shapes, strict=True):
            self._joint_term_slices[term_name] = slice(term_start, term_start + term_shape[0])
            term_start += term_shape[0]
        self._joint_names = env.scene["robot"].joint_names

        # The latest observations of the shown env, as numpy arrays (None until the first step).
        self._joint_readings: dict[str, np.ndarray] | None = None
        self._depth_frames: np.ndarray | None = None

    def show(self, observations: dict[str, torch.Tensor]) -> None:
        """Keep the shown env's observations from this step for the next frame the viewer draws.

        Args:
            observations: the observation groups ``env.step()`` returned, each of shape (num_envs, ...).
        """
        if self._viewer is None and not self._attach_to_viewer():
            return

        # The policy acts on exactly these values: they are the observations after noise.
        student_vector = observations[JOINTS_GROUP][self.shown_env_index].detach().cpu().numpy()
        self._joint_readings = {name: student_vector[part] for name, part in self._joint_term_slices.items()}

        if DEPTH_GROUP in observations:
            # (frames, height, width), 0 = at the camera, 1 = MAX_DEPTH or further. Side by side, oldest first.
            frames = observations[DEPTH_GROUP][self.shown_env_index].detach().cpu().numpy()
            self._depth_frames = np.concatenate(list(frames), axis=1).clip(0.0, 1.0).astype(np.float32)

    def _attach_to_viewer(self) -> bool:
        """Find an open Newton GL viewer and add the panel to it. Returns whether one was found."""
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
                if self._depth_frames is not None:
                    self._draw_depth_frames(imgui)
                self._draw_joint_table(imgui)
        finally:
            imgui.end()

    def _draw_env_picker(self, imgui) -> None:
        """A slider choosing which env's observations are shown."""
        last_env_index = self._env.num_envs - 1
        _, self.shown_env_index = imgui.slider_int("env", self.shown_env_index, 0, last_env_index)
        imgui.text_disabled("Observations after noise: the numbers the policy acts on.")
        imgui.separator()

    def _draw_depth_frames(self, imgui) -> None:
        """The stacked depth frames, oldest on the left."""
        self._image_uploader.log(WINDOW_TITLE, self._depth_frames)
        texture_id = self._image_uploader._images[WINDOW_TITLE].tex_id

        frames_stacked = self._depth_frames.shape[1] // self._depth_frames.shape[0]
        imgui.text(f"Palm camera depth, last {frames_stacked} frames (oldest left, newest right)")
        imgui.text_disabled("black = at the camera, white = 0.40 m or further")
        image_size = imgui.ImVec2(DEPTH_FRAME_DISPLAY_PX * frames_stacked, DEPTH_FRAME_DISPLAY_PX)
        imgui.image(imgui.ImTextureRef(texture_id), image_size)
        imgui.separator()

    def _draw_joint_table(self, imgui) -> None:
        """One row per joint: position reading, speed reading, last action."""
        imgui.text("Joints")
        imgui.text_disabled("position: -1 = lower limit, +1 = upper limit")
        imgui.text_disabled("speed: 0.2 x rad/s.  last action: -1 to +1, the target it sent")
        if not imgui.begin_table("student_joints", 4, imgui.TableFlags_.row_bg.value):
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


def draw_signed_bar(imgui, value: float) -> None:
    """A bar for a value in [-1, 1]: empty at -1, half full at 0, full at +1, with the number written on it."""
    fraction = (float(np.clip(value, -1.0, 1.0)) + 1.0) / 2.0
    imgui.progress_bar(fraction, imgui.ImVec2(-1.0, 0.0), f"{value:+.2f}")
