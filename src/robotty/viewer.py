"""The live views: `Viewer` for your own scripts and `run` for the robotty command."""

import atexit
import os
import shutil
import signal
import sys
import tempfile
import time

import mujoco
import numpy as np

from .camera import Camera, robot_bounds
from .render import Renderer
from .screen import ASCII, Encoder, Terminal, detect_color
from .sim import Simulation

SYNC_ON, SYNC_OFF = "\x1b[?2026h", "\x1b[?2026l"
HELP = (
    "q quit  drag/arrows turn  +/- zoom  p push  space pause  r reset  "
    "w sweep joints  [ ] pick joint  < > move it  c collision shapes"
)
VIEW_HELP = "q close  drag/arrows turn  +/- zoom  space pause  c collision shapes"


def main_body(model):
    """The loose body the camera should follow, if one makes up most of what can move.

    A walking robot is followed. A ball next to a robot hand, or one box out of many, is not.
    """
    free = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
    if not len(free):
        return None
    heaviest = int(free[model.body_subtreemass[free].argmax()])
    return heaviest if model.body_subtreemass[heaviest] > 0.5 * model.body_subtreemass[0] else None


class Display:
    """Draws the scene and status lines, and turns the camera on input."""

    def __init__(self, model, data, terminal, color=None, fps=30):
        self.model = model
        self.terminal = terminal
        self.renderer = Renderer(model)
        self.encoder = Encoder(color or detect_color(os.environ))
        self.camera = Camera.for_model(model, data)
        self.frame_time = 1 / fps
        self.detail = 2  # 2: smooth edges, 1: plain, 0: half size
        self.cost = 0.0
        self.fps = 0.0
        self._last_draw = None
        self._last_mouse = None
        self._lines = None
        self._size = None
        self._follow = main_body(model)
        if self._follow is not None:
            self._seen = data.subtree_com[self._follow].copy()
        if not self.renderer.is_plane.any():
            low, high = robot_bounds(model, data)
            self.renderer.floor_height = float(low[2] - 0.001 * np.linalg.norm(high - low))

    def handle(self, event):
        """Returns True when the event was about the camera."""
        kind, *rest = event
        if kind == "drag" and self._last_mouse:
            x, y = self._last_mouse
            self.camera.orbit((x - rest[0]) * 2.5, (y - rest[1]) * 4)
        if kind in ("press", "drag", "release"):
            self._last_mouse = tuple(rest) if kind != "release" else None
            return True
        if kind == "wheel":
            self.camera.zoom(0.92 if rest[0] > 0 else 1.08)
            return True
        turns = {"left": (8, 0), "right": (-8, 0), "up": (0, -6), "down": (0, 6)}
        key = rest[0]
        if key in turns:
            self.camera.orbit(*turns[key])
        elif key in "+=":
            self.camera.zoom(0.88)
        elif key in "-_":
            self.camera.zoom(1.14)
        elif key in "cC":
            groups = self.renderer.groups
            visual = groups[2] or groups[1]
            groups[:] = [1, 0, 0, 1, 0, 0] if visual else [1, 1, 1, 0, 0, 0]
        else:
            return False
        return True

    def draw(self, data, status, help_line):
        begin = time.perf_counter()
        cols, rows = self.terminal.size()
        if (cols, rows) != self._size:
            self._size, self._lines = (cols, rows), None
            self.encoder.reset()
            self.terminal.write("\x1b[0m\x1b[2J")
            if cols < 20 or rows < 6:
                self.terminal.write("\x1b[1;1H" + "window too small"[: max(cols, 0)])
        if cols < 20 or rows < 6:
            return
        if self._follow is not None:
            step = (data.subtree_com[self._follow] - self._seen) * 0.25
            self._seen += step
            self.camera.lookat += step
        image = self._picture(data, cols, (rows - 2) * 2)
        text = self.encoder.encode(image)
        lines = (status[:cols].ljust(cols), help_line[:cols].ljust(cols))
        if lines != self._lines:
            self._lines = lines
            strong, soft = ("", "") if self.encoder.mode == ASCII else ("\x1b[0;1m", "\x1b[0;2m")
            text += f"\x1b[{rows - 1};1H{strong}{lines[0]}\x1b[{rows};1H{soft}{lines[1]}"
            text += "" if self.encoder.mode == ASCII else "\x1b[0m"
        self.terminal.write(SYNC_ON + text + SYNC_OFF)
        self._measure(begin)

    def _picture(self, data, width, height):
        if self.detail:
            return self.renderer.render(data, self.camera, width, height, self.detail)
        small = self.renderer.render(data, self.camera, (width + 1) // 2, (height + 1) // 2, 1)
        return small.repeat(2, axis=0).repeat(2, axis=1)[:height, :width]

    def _measure(self, begin):
        """Keep the picture moving: less detail when drawing is slow, more when it is fast."""
        now = time.perf_counter()
        self.cost = now - begin if not self.cost else self.cost * 0.8 + (now - begin) * 0.2
        limit = max(self.frame_time, 1 / 22)
        if self.cost > limit and self.detail:
            self.detail, self.cost = self.detail - 1, 0.0
        elif self.cost and self.cost * 5 < limit and self.detail < 2:
            self.detail, self.cost = self.detail + 1, 0.0
        if self._last_draw is not None:
            rate = 1 / max(now - self._last_draw, 1e-6)
            self.fps = rate if not self.fps else self.fps * 0.9 + rate * 0.1
        self._last_draw = now


class _Captured:
    """Keeps printed text in a temporary file while the view is open."""

    encoding = "utf-8"

    def __init__(self):
        self.file = tempfile.TemporaryFile("w+", encoding="utf-8", newline="")
        self.last, self._line = "", ""

    def write(self, text):
        self.file.write(text)
        *done, self._line = (self._line + text).replace("\r", "\n").split("\n")
        self.last = next((line.strip() for line in reversed(done) if line.strip()), self.last)
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return False


class Viewer:
    """Watch your own MuJoCo simulation in the terminal.

    with robotty.Viewer(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()

    Call `sync` as often as you like: it draws at most `fps` times a second.
    Printed text is kept back while the view is open and shown when it closes.
    """

    def __init__(self, model, data, fps=30, color=None, title="robotty"):
        self.model, self.data, self.title = model, data, title
        self.frame_time = 1 / fps
        self._terminal = Terminal()
        if not self._terminal.is_usable():
            raise RuntimeError("robotty.Viewer needs a terminal, but input or output is redirected")
        if model.nbody > 1 and not data.xpos[1:].any():
            mujoco.mj_forward(model, data)  # nothing has been computed yet
        self._display = Display(model, data, self._terminal, color, fps)
        self._streams = None
        self._captured = _Captured()
        self._next = 0.0
        self._running = True
        self._paused = False

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def camera(self):
        return self._display.camera

    def is_running(self):
        return self._running

    def _open(self):
        if self._streams is None and self._running:
            self._terminal.__enter__()
            atexit.register(self.close)
            self._streams = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = self._captured

    def sync(self):
        """Draw the current state if it is time for a new picture."""
        if not self._running:
            return
        self._open()
        while True:
            now = time.perf_counter()
            if now >= self._next:
                self._next = now + self.frame_time
                self._update()
            if not (self._paused and self._running):
                return
            time.sleep(0.01)

    def _update(self):
        try:
            events = self._terminal.events()
        except (EOFError, OSError):
            self.close()
            return
        for event in events:
            if self._display.handle(event):
                continue
            if event == ("key", "q"):
                self.close()
                return
            if event == ("key", " "):
                self._paused = not self._paused
        state = "paused" if self._paused else f"{self._display.fps:.0f} fps"
        status = f" {self.title}  {self.data.time:.2f} s  {state}  {self._captured.last}"
        self._display.draw(self.data, status, " " + VIEW_HELP)

    def close(self):
        """Put the terminal back and show what was printed meanwhile."""
        self._running = False
        if self._streams is None:
            return
        sys.stdout, sys.stderr = self._streams
        self._streams = None
        self._terminal.__exit__()
        self._display.renderer.close()
        atexit.unregister(self.close)
        self._captured.file.seek(0)
        shutil.copyfileobj(self._captured.file, sys.stdout)
        sys.stdout.flush()


def run(loaded, color=None, fps=30):
    """The robotty command: simulate and show until the user quits."""
    # MuJoCo writes warnings to a file in the current folder unless told otherwise.
    unstable = []
    mujoco.set_mju_user_warning(lambda text: unstable.append(str(text)))
    sim = Simulation(loaded.model, loaded.controller)
    terminal = Terminal()
    display = Display(loaded.model, sim.data, terminal, color, fps)
    note = loaded.warnings[0].split("\n")[0] if loaded.warnings else ""
    if not sim.has_motors and sim.joints:
        note = note or "no motors, so physics is off: space turns it on, w sweeps the joints"

    def stop(*_):
        raise SystemExit(0)

    before = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGHUP)}
    show_joint = False
    try:
        with terminal:
            last = time.perf_counter()
            while True:
                for event in terminal.events():
                    if display.handle(event) or event[0] != "key":
                        continue
                    key = event[1]
                    if key in "qQ":
                        return
                    if key == " ":
                        sim.paused = not sim.paused
                    elif key in "pP":
                        sim.push()
                    elif key in "rR":
                        sim.reset()
                        unstable.clear()
                    elif key in "wW":
                        sim.toggle_sweep()
                    elif key in "[]":
                        sim.select(1 if key == "]" else -1)
                        show_joint = True
                    elif key in "<,>.":
                        sim.move_joint(1 if key in ">." else -1)
                        show_joint = True
                    note = ""
                now = time.perf_counter()
                sim.advance(min(now - last, 0.1))
                last = now
                picked = show_joint or sim.sweeping is not None
                display.renderer.highlight = sim.moving_body() if picked else None
                if sim.sweeping is not None:
                    state = "joint sweep"
                elif sim.paused:
                    state = "physics off" if not sim.has_motors else "paused"
                else:
                    state = f"{sim.speed:.1f}x speed"
                if unstable:
                    note = "the physics became unstable: r resets"
                extra = sim.joint_text() if picked else note
                status = f" {loaded.name}  {sim.data.time:.1f} s  {state}  {display.fps:.0f} fps  {extra}"
                display.draw(sim.data, status, " " + HELP)
                time.sleep(max(0.0, display.frame_time - (time.perf_counter() - now)))
    except EOFError:
        return
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
        display.renderer.close()
        mujoco.set_mju_user_warning(None)
