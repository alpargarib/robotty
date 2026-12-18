"""An orbit camera that looks at a point and turns around it."""

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class Camera:
    lookat: np.ndarray = field(default_factory=lambda: np.zeros(3))
    distance: float = 2.0
    azimuth: float = 140.0  # degrees, the direction the camera looks towards
    elevation: float = -18.0  # degrees, negative looks down
    fovy: float = 40.0

    @classmethod
    def for_model(cls, model, data):
        """Frame every body of the robot, ignoring floors and other planes."""
        low, high = robot_bounds(model, data)
        size = max(float(np.linalg.norm(high - low)), 0.02)
        height = float(high[2] - low[2])
        return cls(lookat=(low + high) / 2, distance=max(size * 1.25, height * 1.75))

    def axes(self):
        az, el = np.radians(self.azimuth), np.radians(self.elevation)
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.array([np.sin(az), -np.cos(az), 0.0])
        return forward, right, np.cross(right, forward)

    @property
    def position(self):
        return self.lookat - self.axes()[0] * self.distance

    def rays(self, width, height):
        """Unit directions through each pixel, row by row from the top left."""
        forward, right, up = self.axes()
        half = np.tan(np.radians(self.fovy) / 2)
        # In a narrow window, widen the view so the robot still fits.
        half *= max(1.0, height / width)
        x = (np.arange(width) + 0.5 - width / 2) / (height / 2) * half
        y = (height / 2 - np.arange(height) - 0.5) / (height / 2) * half
        dirs = forward + x[None, :, None] * right + y[:, None, None] * up
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        return self.position, dirs.reshape(-1, 3)

    def orbit(self, d_azimuth, d_elevation):
        self.azimuth = (self.azimuth + d_azimuth) % 360
        self.elevation = float(np.clip(self.elevation + d_elevation, -89, 60))

    def zoom(self, factor):
        self.distance = float(np.clip(self.distance * factor, 1e-3, 1e4))


def robot_bounds(model, data):
    """Lowest and highest corner of all shapes that are not planes."""
    corners = []
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    endless = (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD))
    for g in range(model.ngeom):
        if int(model.geom_type[g]) in endless or model.geom_rgba[g, 3] == 0:
            continue
        center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        rot = data.geom_xmat[g].reshape(3, 3)
        corners.append(data.geom_xpos[g] + (center + signs * half) @ rot.T)
    if not corners:
        return np.full(3, -0.5), np.full(3, 0.5)
    corners = np.concatenate(corners)
    return corners.min(axis=0), corners.max(axis=0)
