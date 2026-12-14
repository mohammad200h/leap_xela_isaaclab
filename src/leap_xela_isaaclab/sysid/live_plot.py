"""A matplotlib window that scrolls one finger's joint angles while a replay runs.

Used by scripts/sysid/live_replay.py (Isaac Lab) and scripts/sysid/live_replay_mujoco.py (MuJoCo).
The caller must select an interactive matplotlib backend (e.g. ``matplotlib.use("TkAgg")``) before
importing pyplot elsewhere; this module only imports pyplot when a LivePlot is created.
"""

import numpy as np

from leap_xela_isaaclab.sysid.hand_model import JOINT_NAMES, UNRELIABLE_JOINTS
from leap_xela_isaaclab.sysid.recordings import Trial

SAMPLE_PERIOD_S = 1.0 / 60.0
"""The recordings' sample period: one replay sample is this much simulated time."""

DISPLAY_NAMES = {
    "recorded": "recorded (real hand)",
    "fitted": "sim, fitted values",
    "mjcf": "sim, original MJCF values",
    "command": "command",
}
"""What the legend calls each hand / signal. "mjcf" is the hand with the MJCF's original values, i.e.
what training uses today, as opposed to the fitted ones."""

# Line look per hand / signal: colour, style, width. Unknown hand names get matplotlib's next colour.
LINE_LOOK = {
    "recorded": ("black", "-", 1.8),
    "fitted": ("tab:red", "-", 1.3),
    "mjcf": ("tab:blue", "-", 1.1),
    "command": ("grey", "--", 0.9),
}


class LivePlot:
    """One subplot per joint of a finger, each showing the command and every hand's angle over the
    last ``history_s`` seconds."""

    def __init__(self, trial: Trial, finger: str, hand_names: list[str], history_s: float, title: str):
        """
        Args:
            trial: the trial being replayed (gives the commands and the time axis).
            finger: "if", "mf", "rf" or "th"; its four joints are plotted.
            hand_names: one name per hand, in the order ``add_sample`` receives them.
            history_s: seconds of history shown.
            title: window title.
        """
        import matplotlib.pyplot as plt

        self._plt = plt
        self.trial = trial
        self.hand_names = hand_names
        self.history_s = history_s
        self.joints = [joint for joint in JOINT_NAMES if joint.startswith(f"{finger}_")]
        self.columns = [JOINT_NAMES.index(joint) for joint in self.joints]

        plt.ion()
        self.figure, axes = plt.subplots(len(self.joints), 1, figsize=(9, 2.2 * len(self.joints)), sharex=True)
        self.axes = np.atleast_1d(axes)
        self.figure.suptitle(title)

        # One line per (joint, signal); their data is filled in as the replay runs.
        self.lines = {}
        for axis, joint in zip(self.axes, self.joints, strict=True):
            for name in ["command", *hand_names]:
                colour, style, width = LINE_LOOK.get(name, (None, "-", 1.2))
                (self.lines[joint, name],) = axis.plot([], [], color=colour, linestyle=style, linewidth=width, label=DISPLAY_NAMES.get(name, name))
            suffix = "  (recorded zero is wrong)" if joint in UNRELIABLE_JOINTS else ""
            axis.set_ylabel(f"{joint}{suffix}\n(rad)", fontsize=8)
            axis.grid(alpha=0.3)
        self.axes[0].legend(loc="upper left", ncol=len(hand_names) + 1, fontsize=8)
        self.axes[-1].set_xlabel("time (s)")
        self.figure.tight_layout()
        self.reset()

    def reset(self) -> None:
        """Forget the drawn history (at the start of a replay)."""
        self.history: dict[str, list[np.ndarray]] = {name: [] for name in self.hand_names}

    def add_sample(self, joint_pos_per_hand: np.ndarray) -> None:
        """Store one sample: (num_hands, 16) joint angles in JOINT_NAMES order, hands in ``hand_names`` order."""
        for hand_index, name in enumerate(self.hand_names):
            self.history[name].append(joint_pos_per_hand[hand_index, self.columns])

    def redraw(self) -> None:
        """Show the last ``history_s`` seconds and let the window process its events."""
        num_samples = len(self.history[self.hand_names[0]])
        if num_samples == 0:
            return
        # Past the trial's end (another hand's trial may be longer) keep counting in sample periods.
        times = np.arange(num_samples) * SAMPLE_PERIOD_S
        window_start = max(0.0, times[-1] - self.history_s)
        visible = times >= window_start
        command_rows = np.clip(np.arange(num_samples), 0, len(self.trial.times) - 1)
        commands = self.trial.commanded_joint_pos[command_rows][:, self.columns]

        for joint_index, (axis, joint) in enumerate(zip(self.axes, self.joints, strict=True)):
            self.lines[joint, "command"].set_data(times[visible], commands[visible, joint_index])
            visible_values = [commands[visible, joint_index]]
            for name in self.hand_names:
                values = np.asarray(self.history[name])[:, joint_index]
                self.lines[joint, name].set_data(times[visible], values[visible])
                visible_values.append(values[visible])
            # Fit the y range to what is visible; at least 0.02 rad tall so a still joint is not all noise.
            low, high = np.min(np.concatenate(visible_values)), np.max(np.concatenate(visible_values))
            margin = 0.08 * max(high - low, 0.02)
            axis.set_ylim(low - margin, high + margin)
        self.axes[-1].set_xlim(window_start, window_start + self.history_s)
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def is_open(self) -> bool:
        return self._plt.fignum_exists(self.figure.number)

    def keep_open(self) -> None:
        """Block until the user closes the window."""
        self._plt.ioff()
        self._plt.show()
