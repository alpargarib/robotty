"""Runs the physics for the interactive view: hold a pose, push, move joints, sweep."""

import time

import mujoco
import numpy as np

SWEEP_SECONDS = 1.6  # per joint
MOVABLE = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))


class Simulation:
    def __init__(self, model, controller=None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.controller = controller
        self.rng = np.random.default_rng(0)
        self.joints = [j for j in range(model.njnt) if int(model.jnt_type[j]) in MOVABLE]
        self.selected = 0
        self.has_motors = model.nu > 0
        self.speed = 1.0  # simulated seconds per real second, measured
        self._find_motors()
        self.reset()
        # Without motors a robot only falls into a heap, so begin with the physics off.
        self.paused = not self.has_motors

    def _find_motors(self):
        """Sort the motors that turn one joint into position servos and plain torque motors."""
        model = self.model
        on_joint = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
        joint = np.where(on_joint, model.actuator_trnid[:, 0], 0)
        movable = on_joint & np.isin(joint, self.joints)
        fixed_gain = model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED
        affine = model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE
        position = affine & (model.actuator_biasprm[:, 1] < 0)
        plain = model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE
        direct = model.actuator_dyntype == mujoco.mjtDyn.mjDYN_NONE
        self.servos = np.flatnonzero(movable & fixed_gain & position)
        self.torque = np.flatnonzero(movable & fixed_gain & plain & direct)
        self.motor_joint = joint

    def reset(self):
        self.sweeping = None
        if self.model.nkey:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.target = self.data.qpos.copy()
        self.base_ctrl = self.data.ctrl.copy()
        self.moved = np.zeros(self.model.nq, dtype=bool)
        if not self.model.nkey:
            self.moved[:] = True  # no given motor commands, so hold the starting pose

    # physics

    def advance(self, seconds, budget=0.05):
        """Simulate this much time, or as much as fits in `budget` real seconds."""
        if self.sweeping is not None:
            self._sweep(seconds)
            return
        if self.paused or seconds <= 0:
            return
        steps = max(1, round(seconds / self.model.opt.timestep))
        stop = time.perf_counter() + budget
        done = 0
        while done < steps:
            self._control()
            mujoco.mj_step(self.model, self.data)
            done += 1
            if time.perf_counter() > stop:
                break
        self.speed += 0.1 * (done / steps - self.speed)

    def _control(self):
        if self.controller:
            self.controller(self.model, self.data)
            return
        model, data = self.model, self.data
        data.ctrl[:] = self.base_ctrl
        address = model.jnt_qposadr[self.motor_joint]
        for i in self.servos:
            if self.moved[address[i]]:
                data.ctrl[i] = self._clip(i, self.target[address[i]] * model.actuator_gear[i, 0])
        for i in self.torque:
            data.ctrl[i] = self._hold(i, address[i], model.jnt_dofadr[self.motor_joint[i]])

    def _hold(self, i, q, v):
        """A spring and damper that keeps a torque motor at its target angle."""
        model, data = self.model, self.data
        strength = model.actuator_ctrlrange[i, 1] if model.actuator_ctrllimited[i] else 50.0
        error = self.target[q] - data.qpos[q]
        wanted = strength / 0.35 * error - strength / 12 * data.qvel[v]
        return self._clip(i, wanted)

    def _clip(self, i, value):
        if self.model.actuator_ctrllimited[i]:
            return np.clip(value, *self.model.actuator_ctrlrange[i])
        return value

    def push(self):
        """Shove the robot sideways, harder for bigger robots."""
        model, data = self.model, self.data
        if self.paused or self.sweeping is not None:
            return
        angle = self.rng.uniform(0, 2 * np.pi)
        if model.njnt and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
            size = float(np.clip(data.subtree_com[model.jnt_bodyid[0], 2], 0.03, 2.0))
            speed = 0.5 * np.sqrt(9.81 * size)
            data.qvel[:2] += speed * np.array([np.cos(angle), np.sin(angle)])
        elif model.nv:
            data.qvel[:] += self.rng.uniform(-2.5, 2.5, model.nv)

    # joints

    @property
    def joint(self):
        return self.joints[self.selected] if self.joints else None

    def select(self, step):
        if self.joints:
            self.selected = (self.selected + step) % len(self.joints)

    def joint_range(self, joint):
        if self.model.jnt_limited[joint]:
            return tuple(self.model.jnt_range[joint])
        if int(self.model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
            return -0.5, 0.5
        return -np.pi, np.pi

    def move_joint(self, direction):
        """Move the chosen joint by a twentieth of its range."""
        if self.joint is None or self.controller and not self.paused:
            return
        low, high = self.joint_range(self.joint)
        q = self.model.jnt_qposadr[self.joint]
        start = self.data.qpos[q] if self.paused else self.target[q]
        self.target[q] = np.clip(start + direction * (high - low) / 20, low, high)
        self.moved[q] = True
        if self.paused:
            self.data.qpos[q] = self.target[q]
            mujoco.mj_forward(self.model, self.data)

    def joint_text(self):
        joint = self.joint
        if joint is None:
            return "no joints"
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint) or f"joint {joint}"
        value = self.data.qpos[self.model.jnt_qposadr[joint]]
        if self.model.jnt_limited[joint]:
            low, high = self.model.jnt_range[joint]
            return f"{name} {value:+.2f} [{low:.2f} to {high:.2f}]"
        return f"{name} {value:+.2f} [no limit]"

    # sweep

    def toggle_sweep(self):
        """Move every joint through its whole range, one after the other, without physics."""
        if self.sweeping is not None:
            self.reset()
        elif self.joints:
            self.reset()
            self.sweeping = 0.0

    def _sweep(self, seconds):
        self.sweeping += seconds
        index = int(self.sweeping / SWEEP_SECONDS)
        self.data.qpos[:] = self.target
        if index >= len(self.joints):
            self.reset()
            return
        self.selected = index
        low, high = self.joint_range(self.joint)
        q = self.model.jnt_qposadr[self.joint]
        home = self.target[q]
        at = (self.sweeping / SWEEP_SECONDS - index) * 4
        self.data.qpos[q] = np.interp(at, [0, 1, 3, 4], [home, high, low, home])
        mujoco.mj_forward(self.model, self.data)

    def moving_body(self):
        """The body moved by the chosen joint."""
        return None if self.joint is None else int(self.model.jnt_bodyid[self.joint])
