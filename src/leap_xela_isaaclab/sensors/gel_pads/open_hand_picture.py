"""A picture of the open hand that keeps only the tactile pads: where each pad pixel lands, for the touch viewer.

Imagine the hand open (fingers straight), with the thumb turned so that its pads face the camera, photographed from
in front of the palm with the fingers pointing up; then erase everything but the pads. ``OpenHandPicture`` works
out, once, which pad pixel covers each pixel of that picture. After that, colouring a new frame is one lookup per
picture pixel.

Picture axes: right = the palm's +x (towards the thumb), up = the palm's +z (towards the fingertips). The camera
looks along the palm's +y, which is the direction the palm pads look into the hand, so the palm faces the viewer.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from .pad_map import GEL_PAD_MAP_PATH, GelPad

HAND_MJCF_DIR = Path(__file__).resolve().parents[4] / "leapXELA_model"
"""Folder of the hand's MJCF files; the pad map names the one it was made from (its "source")."""

PALM_BODY = "palm"

PICTURE_JOINT_ANGLES = {"th_axl": np.pi / 2}
"""The hand's pose in the picture [rad]: every joint at 0 except these. With every joint at 0 the thumb's two flat
pads face along the palm, and the camera would see them edge-on, as lines; turning th_axl by 90 degrees makes them
face the camera, while the thumb stays to the right of the palm. (th_cmc would not do: at 90 degrees it points the
thumb straight at the camera, and its three pads land on one spot.)"""

CAMERA_RIGHT_IN_PALM = np.array([1.0, 0.0, 0.0])
CAMERA_UP_IN_PALM = np.array([0.0, 0.0, 1.0])
"""The photograph's right and up, in the palm's frame. It looks along the palm's +y (see the module docstring)."""

MARGIN = 0.006
"""Empty border around the pads in the picture [m]."""

TILE_REACH = 0.75
"""A picture pixel belongs to the nearest pad pixel if it lies within this many pad-pixel spacings of it; further
away it is background. Above 0.5 closes the gaps between the slightly uneven pixels of a curved fingertip; below 1
keeps the outer edge of each pad sharp."""


class OpenHandPicture:
    """Which pad pixel covers each pixel of the open-hand picture, at full resolution and after pooling.

    Args:
        pads: The pads, in the order the sensor reports them (``GelPadDeformation.pads``).
        pool_size: The policy's pooling; the picture can show the full-resolution pixels or the pooled ones.
        pixels_per_metre: Scale of the picture.
        pad_map_path: The pad map, to find which MJCF the pads were placed on.
    """

    def __init__(
        self,
        pads: tuple[GelPad, ...],
        pool_size: int,
        pixels_per_metre: float = 2500.0,
        pad_map_path: str | Path = GEL_PAD_MAP_PATH,
    ):
        self.pads = pads
        self.pixels_per_metre = pixels_per_metre

        # Where every pad pixel lies in the picture plane [m], one (rows, columns, 2) array per pad.
        mjcf_name = json.loads(Path(pad_map_path).read_text())["source"]
        pixel_places = place_pad_pixels_in_open_hand(pads, HAND_MJCF_DIR / mjcf_name)

        # The picture's size and origin, from the full-resolution pixels (pooling only moves them inward).
        all_valid_places = np.concatenate([pixel_places[pad.name][pad.valid] for pad in pads])
        self.lowest_corner = all_valid_places.min(axis=0) - MARGIN
        highest_corner = all_valid_places.max(axis=0) + MARGIN
        self.width, self.height = np.ceil((highest_corner - self.lowest_corner) * pixels_per_metre).astype(int)

        # For each resolution: the index of the pad pixel shown at each picture pixel, -1 for background.
        self.pixel_index_maps: dict[int, np.ndarray] = {}
        for shown_pool_size in sorted({1, pool_size}):
            places, spacings = self._pooled_places(pixel_places, shown_pool_size)
            self.pixel_index_maps[shown_pool_size] = self._nearest_pixel_map(places, spacings)

    def paint(self, pixel_colours: np.ndarray, pool_size: int, background: tuple[float, float, float]) -> np.ndarray:
        """The picture for one frame: each pad pixel's colour spread over the picture pixels it covers.

        Args:
            pixel_colours: One RGB colour (0 to 1) per pad pixel at that resolution, in sensor order, (num_pixels, 3).
            pool_size: Which resolution the colours are for: 1 or the policy's pooling.
            background: Colour of everything that is not a pad.

        Returns:
            uint8 picture, (height, width, 3).
        """
        # The last row of the palette is the background, so that index -1 picks it.
        palette = np.concatenate([pixel_colours[:, :3], np.asarray(background)[None, :]])
        picture = palette[self.pixel_index_maps[pool_size]]
        return (picture * 255).astype(np.uint8)

    def _pooled_places(self, pixel_places: dict[str, np.ndarray], pool_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Place and spacing [m] of every pixel at this resolution, in sensor order; NaN place where it never reads.

        The spacing is per pixel (see ``pixel_spacings``).

        A pooled pixel sits at the mean place of the valid fine pixels in its block, as it reads their maximum.
        """
        places, spacings = [], []
        for pad in self.pads:
            rows, columns = pad.rows // pool_size, pad.columns // pool_size
            block_places = pixel_places[pad.name].reshape(rows, pool_size, columns, pool_size, 2)
            block_valid = pad.valid.reshape(rows, pool_size, columns, pool_size, 1)
            num_valid = block_valid.sum(axis=(1, 3))
            with np.errstate(invalid="ignore"):
                pad_places = (block_places * block_valid).sum(axis=(1, 3)) / num_valid
            pad_places[num_valid[..., 0] == 0] = np.nan
            places.append(pad_places.reshape(-1, 2))
            spacings.append(pixel_spacings(pad_places).reshape(-1))
        return np.concatenate(places), np.concatenate(spacings)

    def _nearest_pixel_map(self, places: np.ndarray, spacings: np.ndarray) -> np.ndarray:
        """For every picture pixel, the nearest pad pixel within TILE_REACH of its spacing, or -1. (height, width)."""
        readable = ~np.isnan(places[:, 0])
        readable_indices = np.flatnonzero(readable)
        tree = cKDTree(places[readable])

        # Centre of each picture pixel in the picture plane [m]; picture row 0 is the top, the fingertips.
        column_centres = self.lowest_corner[0] + (np.arange(self.width) + 0.5) / self.pixels_per_metre
        row_centres = self.lowest_corner[1] + self.height / self.pixels_per_metre
        row_centres = row_centres - (np.arange(self.height) + 0.5) / self.pixels_per_metre
        grid = np.stack(np.meshgrid(column_centres, row_centres), axis=-1).reshape(-1, 2)

        distances, nearest = tree.query(grid)
        nearest_pixel = readable_indices[nearest]
        covered = distances <= TILE_REACH * spacings[nearest_pixel]
        return np.where(covered, nearest_pixel, -1).reshape(self.height, self.width)


def place_pad_pixels_in_open_hand(pads: tuple[GelPad, ...], mjcf_path: Path) -> dict[str, np.ndarray]:
    """Where each pad pixel lies in the open-hand picture [m]: pad name -> (rows, columns, 2), (right, up).

    1. Pose the hand as in PICTURE_JOINT_ANGLES and find each pad link's pose relative to the palm (MuJoCo
       kinematics).
    2. Project every pad pixel onto the picture: its position along the camera's right and up.
    """
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    # MjData starts at the model's reference pose, qpos0, which is every joint at 0 for this hand.
    for joint_name, angle in PICTURE_JOINT_ANGLES.items():
        data.qpos[model.joint(joint_name).qposadr[0]] = angle
    mujoco.mj_kinematics(model, data)
    palm_rotation = data.body(PALM_BODY).xmat.reshape(3, 3)
    palm_position = data.body(PALM_BODY).xpos

    places = {}
    for pad in pads:
        # 1. The pad's pixels in the palm's frame.
        link = data.body(pad.body)
        link_rotation = link.xmat.reshape(3, 3)
        points_w = pad.surface_points.reshape(-1, 3) @ link_rotation.T + link.xpos
        points_in_palm = (points_w - palm_position) @ palm_rotation

        # 2. Their places in the picture.
        pixel_places = np.stack([points_in_palm @ CAMERA_RIGHT_IN_PALM, points_in_palm @ CAMERA_UP_IN_PALM], axis=1)
        places[pad.name] = pixel_places.reshape(pad.rows, pad.columns, 2)
    return places


def pixel_spacings(pixel_places: np.ndarray) -> np.ndarray:
    """For every pixel of one pad, the distance to its farthest readable grid neighbour [m], (rows, columns).

    Per pixel, not one number per pad: a fingertip's pixels sit on an angle grid whose spacing in the picture changes
    across the tip, and any one number leaves stripes of background in some part of it. NaN places (pixels that
    never read) are skipped; a pixel with no readable neighbour gets the pad's median spacing.
    """
    rows, columns = pixel_places.shape[:2]
    farthest = np.full((rows, columns), np.nan)
    for row_step, column_step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        neighbour = np.full_like(pixel_places, np.nan)
        target_rows = slice(max(-row_step, 0), rows - max(row_step, 0))
        source_rows = slice(max(row_step, 0), rows - max(-row_step, 0))
        target_columns = slice(max(-column_step, 0), columns - max(column_step, 0))
        source_columns = slice(max(column_step, 0), columns - max(-column_step, 0))
        neighbour[target_rows, target_columns] = pixel_places[source_rows, source_columns]
        distance = np.linalg.norm(neighbour - pixel_places, axis=-1)
        farthest = np.fmax(farthest, distance)
    return np.where(np.isnan(farthest), np.nanmedian(farthest), farthest)
