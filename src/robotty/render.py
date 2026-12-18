"""Draws a MuJoCo scene on the CPU by shooting rays at it.

MuJoCo's ray casting gives the distance, shape and surface direction for every
pixel, so no OpenGL, GPU or display is needed.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

FLOOR = -2
SKY = -1

SKY_TOP = np.array([0.045, 0.055, 0.085])
SKY_LOW = np.array([0.13, 0.15, 0.20])
FLOOR_DARK = np.array([0.115, 0.135, 0.175])
FLOOR_LIGHT = np.array([0.175, 0.20, 0.25])
SUN = np.array([-0.45, 0.35, 0.82]) / np.linalg.norm([-0.45, 0.35, 0.82])
RAY_LIMIT = 1e10


def visible_groups(model):
    """Groups 0 to 2 hold what should be seen; 3 and up usually hold collision shapes."""
    groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    solid = model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE
    if solid.any() and not np.isin(model.geom_group[solid], (0, 1, 2)).any():
        groups[:] = 1
    return groups


def geom_colors(model):
    colors = model.geom_rgba[:, :3].astype(float).copy()
    for g in range(model.ngeom):
        mat = model.geom_matid[g]
        if mat < 0:
            continue
        colors[g] = model.mat_rgba[mat, :3]
        tex = model.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]
        if tex >= 0:
            channels = model.tex_nchannel[tex]
            start = model.tex_adr[tex]
            size = model.tex_width[tex] * model.tex_height[tex] * channels
            pixels = model.tex_data[start : start + size].reshape(-1, channels)
            colors[g] = colors[g] * pixels[:, :3].mean(axis=0) / 255
    return colors


class Renderer:
    def __init__(self, model, threads=None):
        self.model = model
        self.threads = threads or min(8, os.cpu_count() or 1)
        self.groups = visible_groups(model)
        self.colors = geom_colors(model)
        self.is_plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        self.floor_height = None  # set to draw a floor that is not part of the model
        self.highlight = None  # body id to tint
        self._pool = ThreadPoolExecutor(self.threads)
        # MuJoCo uses scratch memory inside MjData, so each thread needs its own.
        self._copies = [mujoco.MjData(model) for _ in range(self.threads)]

    def close(self):
        self._pool.shutdown(wait=True)

    def cast(self, origin, dirs):
        """Return (distance, geom id, normal). Distance is -1 where nothing is hit."""
        n = len(dirs)
        dist, geom, normal = np.empty(n), np.empty(n, np.int32), np.empty((n, 3))

        def job(k):
            part = slice(k, n, self.threads)
            vec = np.ascontiguousarray(dirs[part])
            count = len(vec)
            if not count:
                return
            d, g, nrm = np.empty(count), np.empty(count, np.int32), np.zeros(count * 3)
            mujoco.mj_multiRay(
                self.model, self._copies[k], origin, vec.ravel(), self.groups,
                True, -1, g, d, nrm, count, RAY_LIMIT,
            )  # fmt: skip
            dist[part], geom[part], normal[part] = d, g, nrm.reshape(-1, 3)

        list(self._pool.map(job, range(self.threads)))
        geom[dist < 0] = SKY
        return dist, geom, normal

    def render(self, data, camera, width, height, samples=2):
        """Return an image as an array of shape (height, width, 3), 0 to 255."""
        for copy in self._copies:
            mujoco.mj_copyData(copy, self.model, data)
        origin, dirs = camera.rays(width * samples, height * samples)
        dist, geom, normal = self.cast(origin, dirs)
        if self.floor_height is not None:
            self._add_floor(origin, dirs, dist, geom, normal)
        color = self._shade(origin, dirs, dist, geom, normal, camera)
        color = color.reshape(height, samples, width, samples, 3).mean(axis=(1, 3))
        return (np.clip(color, 0, 1) ** (1 / 1.5) * 255 + 0.5).astype(np.uint8)

    def _add_floor(self, origin, dirs, dist, geom, normal):
        down = dirs[:, 2] < -1e-9
        reach = np.full(len(dirs), np.inf)
        reach[down] = (self.floor_height - origin[2]) / dirs[down, 2]
        hit = (reach > 0) & np.isfinite(reach) & ((dist < 0) | (reach < dist))
        dist[hit], geom[hit], normal[hit] = reach[hit], FLOOR, (0, 0, 1)

    def _shade(self, origin, dirs, dist, geom, normal, camera):
        fade = np.clip(dirs[:, 2:3] * 1.6 + 0.35, 0, 1)
        sky = SKY_LOW * (1 - fade) + SKY_TOP * fade
        color = sky.copy()
        hit = geom != SKY
        if not hit.any():
            return color
        d, g, view = dist[hit], geom[hit], dirs[hit]
        n = normal[hit]
        n = np.where((n * view).sum(axis=1, keepdims=True) > 0, -n, n)
        points = origin + view * d[:, None]
        floor = (g == FLOOR) | ((g >= 0) & self.is_plane[g])

        base = np.empty((len(g), 3))
        body = ~floor
        # Lift blacks a little, or dark robots vanish into their own shadow.
        base[body] = 0.035 + 0.965 * self.colors[g[body]] ** 1.5
        if self.highlight is not None:
            chosen = body.copy()
            chosen[body] = self.model.geom_bodyid[g[body]] == self.highlight
            base[chosen] = base[chosen] * 0.35 + np.array([1.0, 0.45, 0.08]) * 0.65
        tile = _nice_step(camera.distance / 5)
        cells = np.floor(points[floor, :2] / tile + 1e-6).astype(np.int64).sum(axis=1) % 2
        base[floor] = np.where(cells[:, None] == 1, FLOOR_LIGHT, FLOOR_DARK)

        lit = ~self._shadowed(points, n, camera) * np.clip(n @ SUN, 0, None)
        sky_part = 0.5 + 0.5 * n[:, 2]
        facing = np.clip(-(n * view).sum(axis=1), 0, 1)
        light = 0.16 + 0.22 * sky_part + 0.75 * lit + 0.22 * facing
        half = SUN - view
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        shine = np.clip((n * half).sum(axis=1), 0, 1) ** 40 * (lit > 0) * body * 0.25
        rim = (1 - facing) ** 3 * body * 0.10
        shaded = base * light[:, None] + (shine + rim)[:, None]
        # Let the floor melt into the background so there is no hard horizon.
        mist = np.where(floor, np.clip((d / camera.distance - 1.1) / 2.8, 0, 1), 0)[:, None]
        color[hit] = shaded * (1 - mist) + sky[hit] * mist
        return color

    def _shadowed(self, points, normals, camera):
        """Look at each point from far away in the sun and see if something is in front."""
        away = camera.distance * 12
        sun = camera.lookat + SUN * away
        to_point = points + normals * camera.distance * 2e-3 - sun
        length = np.linalg.norm(to_point, axis=1)
        dist, geom, _ = self.cast(sun, to_point / length[:, None])
        return (geom != SKY) & (dist < length - camera.distance * 4e-3)


def _nice_step(value):
    """Round to 1, 2 or 5 times a power of ten, so floor tiles have a readable size."""
    power = 10.0 ** np.floor(np.log10(value))
    return power * min((1, 2, 5, 10), key=lambda s: abs(s * power - value))
