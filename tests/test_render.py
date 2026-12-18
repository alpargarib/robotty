import mujoco
import numpy as np
import pytest

from robotty.camera import Camera
from robotty.render import Renderer, _nice_step

BALL = """<mujoco><worldbody>
<geom type="sphere" size=".5" rgba="1 0 0 1"/>{extra}</worldbody></mujoco>"""


def scene(extra=""):
    model = mujoco.MjModel.from_xml_string(BALL.format(extra=extra))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_center_ray_points_at_the_target():
    cam = Camera(lookat=np.array([1.0, 2, 3]), distance=4)
    pos, dirs = cam.rays(101, 51)
    middle = dirs.reshape(51, 101, 3)[25, 50]
    assert np.allclose(pos + middle * 4, [1, 2, 3])
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1)


def test_left_and_top_are_not_mirrored():
    cam = Camera(azimuth=90, elevation=0)  # looks along +y, so +x is right and +z is up
    _, dirs = cam.rays(20, 20)
    dirs = dirs.reshape(20, 20, 3)
    assert dirs[10, 0, 0] < 0 < dirs[10, 19, 0]
    assert dirs[0, 10, 2] > 0 > dirs[19, 10, 2]


@pytest.mark.parametrize("threads", [1, 3, 8])
def test_ray_distance_to_a_ball_is_exact(threads):
    model, data = scene()
    renderer = Renderer(model, threads=threads)
    for copy in renderer._copies:
        mujoco.mj_copyData(copy, model, data)
    origin = np.array([-3.0, 0, 0])
    dist, geom, normal = renderer.cast(origin, np.array([[1.0, 0, 0], [0, 0, 1.0]]))
    assert dist[0] == pytest.approx(2.5) and geom[0] == 0
    assert np.allclose(normal[0], [-1, 0, 0], atol=1e-6)
    assert geom[1] == -1


def test_ball_is_red_and_background_is_dark():
    model, data = scene()
    image = Renderer(model).render(data, Camera(distance=3), 40, 40)
    assert image.shape == (40, 40, 3) and image.dtype == np.uint8
    r, g, b = image[20, 20].astype(int)
    assert r > 100 and r > 2 * g and r > 2 * b
    assert image[0, 0].max() < 110


def test_ball_casts_a_shadow_on_the_floor():
    model, data = scene()
    cam = Camera(distance=5, elevation=-45)
    renderer = Renderer(model)
    renderer.floor_height = -0.5
    points = np.array([[0.4, -0.35, -0.5], [3.0, 3.0, -0.5]])
    for copy in renderer._copies:
        mujoco.mj_copyData(copy, model, data)
    shadow = renderer._shadowed(points, np.array([[0.0, 0, 1], [0, 0, 1]]), cam)
    assert shadow.tolist() == [True, False]


def test_collision_shapes_are_hidden_unless_they_are_all_there_is():
    model, _ = scene('<geom type="box" size="2 2 2" group="3"/>')
    assert Renderer(model).groups.tolist() == [1, 1, 1, 0, 0, 0]
    model.geom_group[:] = 3
    assert Renderer(model).groups.all()


def test_camera_frames_the_robot_and_not_the_endless_floor():
    model, data = scene('<geom type="plane" size="0 0 1" pos="0 0 -.5"/>')
    cam = Camera.for_model(model, data)
    assert np.allclose(cam.lookat, 0, atol=1e-6) and 1 < cam.distance < 4


def test_tile_sizes():
    assert [_nice_step(v) for v in (0.013, 0.4, 3.1)] == pytest.approx([0.01, 0.5, 2.0])
