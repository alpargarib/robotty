import mujoco
import numpy as np
import pytest

from robotty import builtin
from robotty.sim import SWEEP_SECONDS, Simulation
from robotty.viewer import main_body

ARM = """<mujoco><worldbody><body><joint name="a" axis="0 1 0" range="-90 90" limited="true"/>
<geom type="capsule" fromto="0 0 0 .5 0 0" size=".03" mass="1"/></body></worldbody>{motor}</mujoco>"""
TORQUE = '<actuator><motor joint="a" ctrlrange="-30 30" ctrllimited="true"/></actuator>'
SERVO = '<actuator><position joint="a" kp="100" kv="10"/></actuator>'


def upright(data):
    return 1 - 2 * (data.qpos[4] ** 2 + data.qpos[5] ** 2)


def simulate(sim, seconds):
    for _ in range(round(seconds / 0.05)):
        sim.advance(0.05, budget=10)


def test_built_in_robot_walks_forward():
    sim = Simulation(builtin.model(), builtin.walk)
    simulate(sim, 8)
    assert sim.data.qpos[0] > 2 and abs(sim.data.qpos[1]) < 1 and upright(sim.data) > 0.95


def test_built_in_robot_survives_most_pushes():
    stood = 0
    for seed in range(10):
        sim = Simulation(builtin.model(), builtin.walk)
        sim.rng = np.random.default_rng(seed)
        simulate(sim, 2)
        sim.push()
        simulate(sim, 4)
        stood += upright(sim.data) > 0.8
    assert stood >= 8


@pytest.mark.parametrize("motor", [TORQUE, SERVO])
def test_arm_holds_its_pose_against_gravity(motor):
    sim = Simulation(mujoco.MjModel.from_xml_string(ARM.format(motor=motor)))
    assert not sim.paused
    simulate(sim, 3)
    assert abs(sim.data.qpos[0]) < 0.12


@pytest.mark.parametrize("motor", [TORQUE, SERVO])
def test_moved_joint_goes_to_its_new_target(motor):
    sim = Simulation(mujoco.MjModel.from_xml_string(ARM.format(motor=motor)))
    for _ in range(4):
        sim.move_joint(-1)
    simulate(sim, 3)
    assert sim.data.qpos[0] == pytest.approx(-np.pi / 5, abs=0.12)


def test_robot_without_motors_starts_with_physics_off():
    sim = Simulation(mujoco.MjModel.from_xml_string(ARM.format(motor="")))
    simulate(sim, 1)
    assert sim.paused and sim.data.qpos[0] == 0
    for _ in range(50):
        sim.move_joint(1)
    assert sim.data.qpos[0] == pytest.approx(np.pi / 2)


def test_sweep_visits_both_limits_and_comes_back():
    sim = Simulation(mujoco.MjModel.from_xml_string(ARM.format(motor="")))
    sim.toggle_sweep()
    seen = []
    while sim.sweeping is not None:
        sim.advance(SWEEP_SECONDS / 80)
        seen.append(sim.data.qpos[0])
    assert max(seen) == pytest.approx(np.pi / 2, abs=0.1)
    assert min(seen) == pytest.approx(-np.pi / 2, abs=0.1)
    assert sim.data.qpos[0] == 0


def test_model_with_no_joints_and_site_motor():
    plain = Simulation(mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='1'/></worldbody></mujoco>"))  # fmt: skip
    for action in (plain.push, plain.toggle_sweep, plain.reset):
        action()
    plain.select(1), plain.move_joint(1), plain.advance(0.1)
    assert plain.joint_text() == "no joints"
    drone = """<mujoco><worldbody><body><freejoint/><geom size=".1"/><site name="s"/></body></worldbody>
    <actuator><general site="s" gear="0 0 1 0 0 0"/><general site="s" gear="0 0 0 0 0 1"/></actuator></mujoco>"""
    sim = Simulation(mujoco.MjModel.from_xml_string(drone))
    simulate(sim, 0.2)
    assert len(sim.torque) == len(sim.servos) == 0


def test_camera_follows_a_robot_but_not_one_object_of_many():
    assert main_body(builtin.model()) == 1
    ball = '<body pos="{} 0 1"><freejoint/><geom size=".1" mass="{}"/></body>'
    world = "<mujoco><worldbody>{}</worldbody></mujoco>"
    robot_and_ball = world.format(ball.format(0, 1) + ball.format(1, 9))
    assert main_body(mujoco.MjModel.from_xml_string(robot_and_ball)) == 2
    many = world.format("".join(ball.format(i, 1) for i in range(5)))
    assert main_body(mujoco.MjModel.from_xml_string(many)) is None
    assert main_body(mujoco.MjModel.from_xml_string(ARM.format(motor=""))) is None
