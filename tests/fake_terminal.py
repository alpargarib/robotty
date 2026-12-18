"""Runs a command in a pseudo terminal and keeps track of what its screen shows."""

import fcntl
import os
import pty
import re
import select
import signal
import struct
import subprocess
import termios
import time

import numpy as np

TOKEN = re.compile(r"\x1b\[([?0-9;]*)([A-Za-z])|([^\x1b])", re.S)


class Screen:
    """Understands exactly the codes robotty writes, and nothing more."""

    def __init__(self, cols, rows):
        self.resize(cols, rows)
        self.modes, self.row, self.col = set(), 0, 0
        self.fg = self.bg = (0, 0, 0)

    def resize(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.chars = np.full((rows, cols), " ")
        self.fgs = np.zeros((rows, cols, 3), np.uint8)
        self.bgs = np.zeros((rows, cols, 3), np.uint8)

    def feed(self, text):
        for args, code, char in TOKEN.findall(text):
            if char:
                self._put(char)
            elif code in "hl" and args.startswith("?"):
                (self.modes.add if code == "h" else self.modes.discard)(args[1:])
            elif code == "H":
                self.row, self.col = (int(a) - 1 for a in args.split(";"))
            elif code == "J":
                self.resize(self.cols, self.rows)
            elif code == "m":
                self._color(args)

    def _put(self, char):
        if char == "\r":
            self.col = 0
        elif char == "\n":
            self.row = min(self.row + 1, self.rows - 1)
        elif self.row < self.rows and self.col < self.cols:
            self.chars[self.row, self.col] = char
            self.fgs[self.row, self.col], self.bgs[self.row, self.col] = self.fg, self.bg
            self.col += 1

    def _color(self, args):
        if args.startswith(("38;2", "48;2")):
            rgb = tuple(int(a) for a in args.split(";")[2:])
            if args.startswith("38"):
                self.fg = rgb
            else:
                self.bg = rgb
        elif args.split(";")[0] in ("", "0"):
            self.fg, self.bg = (200, 200, 200), (0, 0, 0)

    def pixels(self):
        """The picture area as pixels, two per cell."""
        top = np.where((self.chars == "▀")[..., None], self.fgs, self.bgs)
        return np.stack([top, self.bgs], axis=1).reshape(self.rows * 2, self.cols, 3)[:-4]

    def line(self, number):
        return "".join(self.chars[number])


# The shell stays around after the command, to compare the terminal settings. On
# macOS the terminal stops working as soon as the first program in it is gone.
WRAPPER = """trap : INT
before=$(stty -g); "$@"; code=$?
[ "$before" = "$(stty -g)" ] && echo SETTINGS-SAME || echo SETTINGS-CHANGED
exit $code"""


class FakeTerminal:
    def __init__(self, command, cols=80, rows=24, env=None):
        self.screen = Screen(cols, rows)
        self.raw = ""
        self.master, self.slave = pty.openpty()
        self.resize(cols, rows, tell=False)
        clean = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/"), "LANG": "C.UTF-8",
                 "TERM": "xterm-256color", "COLORTERM": "truecolor", "PYTHONUTF8": "1", "PYTHON_COLORS": "0"}  # fmt: skip
        self.process = subprocess.Popen(
            ["/bin/sh", "-c", WRAPPER, "sh", *command], stdin=self.slave, stdout=self.slave, stderr=self.slave,
            env=clean | (env or {}), start_new_session=True,
            preexec_fn=self._become_terminal_program,
        )  # fmt: skip
        self._pending = b""

    @staticmethod
    def _become_terminal_program():
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)
        # Background jobs inherit "ignore Ctrl+C". A real terminal does not do that.
        signal.signal(signal.SIGINT, signal.SIG_DFL)

    def resize(self, cols, rows, tell=True):
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        if tell:
            self.screen.resize(cols, rows)

    def send(self, text):
        os.write(self.master, text.encode())

    def read(self, seconds=0.0):
        stop = time.monotonic() + seconds
        while True:
            left = max(0, stop - time.monotonic())
            if self._pending and not left:
                return
            if not select.select([self.master], [], [], min(left, 0.02))[0]:
                # Nothing more is coming, so what was held back is complete.
                self._feed(self._pending)
                self._pending = b""
                if not left:
                    return
                continue
            try:
                chunk = os.read(self.master, 1 << 16)
            except OSError:
                return
            if not chunk:
                return
            self._pending += chunk
            # Hold back text that may end inside a code or a character.
            cut = self._pending.rfind(b"\x1b")
            if cut > 0:
                ready, self._pending = self._pending[:cut], self._pending[cut:]
                self._feed(ready)

    def _feed(self, ready):
        text = ready.decode("utf-8", "replace")
        self.raw += text
        self.screen.feed(text)

    def wait_for(self, check, seconds=10):
        stop = time.monotonic() + seconds
        while time.monotonic() < stop:
            self.read(0.05)
            if check(self.screen):
                return
        raise AssertionError(f"never happened. Last status: {self.screen.line(-2)!r}\n{self.raw[-500:]!r}")

    def signal(self, number):
        child = subprocess.check_output(["pgrep", "-P", str(self.process.pid)], text=True)
        os.kill(int(child.split()[0]), number)

    def wait_exit(self, seconds=15):
        stop = time.monotonic() + seconds
        while self.process.poll() is None and time.monotonic() < stop:
            self.read(0.05)
        self.read(0.1)
        self._feed(self._pending)
        self._pending = b""
        return self.process.poll()

    def settings_restored(self):
        return "SETTINGS-SAME" in self.raw and not self.screen.modes & {
            "1049", "1002", "1006", "2026",
        }  # fmt: skip

    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
        # macOS lets a killed program go only after its last output has been read.
        while self.process.poll() is None:
            if select.select([self.master], [], [], 0.05)[0]:
                os.read(self.master, 1 << 16)
        os.close(self.master)
        os.close(self.slave)
