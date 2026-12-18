"""The built-in robot and a small walking rhythm for it."""

from importlib.resources import files

import mujoco
import numpy as np

STEPS_PER_SECOND = 2.8
STRIDE = 0.05  # metres the foot swings forward and back
LIFT = 0.06  # metres the foot rises
HEIGHT = 0.27  # metres from hip to foot
LEG = 0.18  # thigh and shin length
SIDES = np.array([0.0, np.pi, np.pi, 0.0])  # opposite corners move together


def model():
    xml = files("robotty").joinpath("assets/robotty.xml").read_text()
    made = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(made)
    walk(made, data)
    # Fill the "home" keyframe with the standing pose of the walk.
    made.key_ctrl[0] = data.ctrl
    made.key_qpos[0] = [0, 0, HEIGHT + 0.03, 1, 0, 0, 0, *data.ctrl]
    return made


def walk(_model, data):
    """Set the joint targets for a trot: feet trace a flat loop, two at a time."""
    start = min(data.time / 1.5, 1.0)  # ease into the first steps
    phase = 2 * np.pi * STEPS_PER_SECOND * data.time + SIDES
    x = STRIDE * start * np.cos(phase) - 0.01
    z = -HEIGHT + LIFT * start * np.clip(-np.sin(phase), 0, None)
    reach = np.clip(np.hypot(x, z) / (2 * LEG), 0.2, 0.995)
    bend = np.arccos(reach)
    thigh = np.arctan2(-x, -z) + bend
    data.ctrl[0::3] = _balance(data)
    data.ctrl[1::3] = thigh
    data.ctrl[2::3] = -2 * bend


def _balance(data):
    """Step sideways in the direction the body falls."""
    if len(data.qvel) < 6:
        return 0.0
    w, x, y, z = data.qpos[3:7]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return float(np.clip(-0.4 * roll - 0.04 * data.qvel[3], -0.4, 0.4))
