"""The real program, running in a pseudo terminal with no display available."""

import signal
import sys

import pytest
from fake_terminal import FakeTerminal

ROBOTTY = [sys.executable, "-m", "robotty"]
VIEW = """
import mujoco, robotty
model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="1 1 1"/>
<body pos="0 0 1"><freejoint/><geom size=".2" rgba="1 0 0 1"/></body></worldbody></mujoco>''')
data = mujoco.MjData(model)
with robotty.Viewer(model, data) as viewer:
    print("first line")
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        {extra}
print("after", viewer.is_running())
"""


@pytest.fixture
def start():
    opened = []

    def run(command, **options):
        opened.append(FakeTerminal(command, **options))
        return opened[-1]

    yield run
    for terminal in opened:
        terminal.close()


def playing(screen):
    return "x speed" in screen.line(-2) and "space pause" in screen.line(-1)


def orange(screen):
    picture = screen.pixels().astype(int)
    return int(((picture[..., 0] > 150) & (picture[..., 2] < 110)).sum())


def test_starts_draws_and_quits(start):
    terminal = start(ROBOTTY, cols=100, rows=30)
    terminal.wait_for(playing)
    assert orange(terminal.screen) > 50
    terminal.send("q")
    assert terminal.wait_exit() == 0
    assert terminal.settings_restored()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_stop_signals_restore_the_terminal(start, number):
    terminal = start(ROBOTTY)
    terminal.wait_for(playing)
    terminal.signal(number)
    assert terminal.wait_exit() == 0
    assert terminal.settings_restored()


def test_ctrl_c_restores_the_terminal_without_a_traceback(start):
    terminal = start(ROBOTTY)
    terminal.wait_for(playing)
    terminal.send("\x03")
    assert terminal.wait_exit() == 130
    assert terminal.settings_restored() and "Traceback" not in terminal.raw


def test_ctrl_z_is_ignored(start):
    terminal = start(ROBOTTY)
    terminal.wait_for(playing)
    terminal.send("\x1a")
    terminal.send(" ")
    terminal.wait_for(lambda screen: "paused" in screen.line(-2))


def test_keys_change_the_picture(start):
    terminal = start(ROBOTTY)
    terminal.wait_for(playing)
    terminal.send(" ")
    terminal.wait_for(lambda screen: "paused" in screen.line(-2))
    terminal.read(0.5)
    before = terminal.screen.pixels().copy()
    terminal.send("\x1b[C\x1b[C")
    terminal.read(0.5)
    assert (terminal.screen.pixels() != before).mean() > 0.2
    terminal.send("w")
    terminal.wait_for(lambda screen: "joint sweep  " in screen.line(-2) and "FL_hip" in screen.line(-2))


def test_resize_and_tiny_window(start):
    terminal = start(ROBOTTY)
    terminal.wait_for(playing)
    terminal.resize(18, 5)
    terminal.wait_for(lambda screen: "too small" in "".join(screen.chars.ravel()))
    terminal.resize(120, 35)
    terminal.wait_for(lambda screen: playing(screen) and orange(screen) > 50)


def test_viewer_keeps_prints_out_of_the_picture(start):
    terminal = start([sys.executable, "-c", VIEW.format(extra="print('step', data.time)")])
    terminal.wait_for(lambda screen: "step" in screen.line(-2))
    assert set(terminal.screen.chars[:-2].ravel().tolist()) <= {" ", "▀"}
    terminal.send("q")
    assert terminal.wait_exit() == 0
    assert terminal.settings_restored()
    tail = terminal.raw.split("\x1b[?1049l")[1]
    assert "first line" in tail and "after False" in tail


def test_viewer_crash_restores_the_terminal_then_shows_the_error(start):
    crash = "if data.time > .3: raise ValueError('boom')"
    terminal = start([sys.executable, "-c", VIEW.format(extra=crash)])
    assert terminal.wait_exit() == 1
    assert terminal.settings_restored()
    assert "ValueError: boom" in terminal.raw.split("\x1b[?1049l")[1]


def test_viewer_pause_stops_the_script(start):
    terminal = start([sys.executable, "-c", VIEW.format(extra="pass")])
    terminal.wait_for(lambda screen: "fps" in screen.line(-2))
    terminal.send(" ")
    terminal.wait_for(lambda screen: "paused" in screen.line(-2))
    clock = terminal.screen.line(-2).split()[1]
    terminal.read(0.5)
    assert terminal.screen.line(-2).split()[1] == clock
