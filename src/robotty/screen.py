"""Turns pictures into terminal text, and terminal input into key and mouse events."""

import os
import re
import select
import shutil
import sys
import termios
import tty

import numpy as np

TRUECOLOR, COLOR256, ASCII = "truecolor", "256", "ascii"
RAMP = np.array(list(" .:-=+*#%@"))
TRUECOLOR_TERMS = ("kitty", "alacritty", "ghostty", "wezterm", "foot", "direct")


def detect_color(env):
    if env.get("COLORTERM", "").lower() in ("truecolor", "24bit"):
        return TRUECOLOR
    term = env.get("TERM", "")
    if any(name in term for name in TRUECOLOR_TERMS):
        return TRUECOLOR
    if term in ("", "dumb") or "NO_COLOR" in env:
        return ASCII
    return COLOR256


def to_256(rgb):
    """Nearest colour of the 256 colour palette: the 6x6x6 cube or the grey steps."""
    rgb = rgb.astype(np.int32)
    levels = np.array([0, 95, 135, 175, 215, 255])
    cube = np.abs(rgb[..., None] - levels).argmin(axis=-1)
    grey = np.clip((rgb.mean(axis=-1) - 3) // 10, 0, 23).astype(np.int32)
    cube_error = ((levels[cube] - rgb) ** 2).sum(axis=-1)
    grey_error = (((8 + grey * 10)[..., None] - rgb) ** 2).sum(axis=-1)
    index = 16 + cube @ np.array([36, 6, 1])
    return np.where(grey_error < cube_error, 232 + grey, index)


class Encoder:
    """Writes only the character cells that changed since the last picture.

    Each cell shows two pixels, one above the other, using the half block character.
    """

    def __init__(self, mode=TRUECOLOR, tolerance=3):
        self.mode = mode
        self.tolerance = tolerance
        self.shown = None

    def reset(self):
        self.shown = None

    def encode(self, image, top=0):
        rows, cols = image.shape[0] // 2, image.shape[1]
        cells = image[: rows * 2].reshape(rows, 2, cols, 3).transpose(0, 2, 1, 3)
        if self.mode == COLOR256:
            cells = to_256(cells)[..., None]
            changed = self._changed(cells, 0)
        elif self.mode == ASCII:
            light = cells.mean(axis=(2, 3)) / 255
            cells = np.clip((light - 0.22) * 1.5 * (len(RAMP) - 1), 0, len(RAMP) - 1).astype(np.int32)
            cells = cells[..., None, None]
            changed = self._changed(cells, 0)
        else:
            cells = cells.astype(np.int16)
            changed = self._changed(cells, self.tolerance)
        self.shown[changed] = cells[changed]
        return self._write(changed, top)

    def _changed(self, cells, tolerance):
        if self.shown is None or self.shown.shape != cells.shape:
            self.shown = cells.copy()
            return np.ones(cells.shape[:2], dtype=bool)
        return np.abs(cells - self.shown).max(axis=(2, 3)) > tolerance

    def _write(self, changed, top):
        ys, xs = np.nonzero(changed)
        if not len(ys):
            return ""
        out, last_fg, last_bg, next_cell = [], None, None, None
        values = self.shown[ys, xs].reshape(len(ys), -1).tolist()
        for y, x, value in zip(ys.tolist(), xs.tolist(), values):
            if (y, x) != next_cell:
                out.append(f"\x1b[{y + top + 1};{x + 1}H")
            next_cell = (y, x + 1)
            if self.mode == ASCII:
                out.append(RAMP[value[0]])
                continue
            if self.mode == COLOR256:
                fg, bg = f"5;{value[0]}", f"5;{value[1]}"
            else:
                r, g, b, r2, g2, b2 = value
                fg, bg = f"2;{r};{g};{b}", f"2;{r2};{g2};{b2}"
            if bg != last_bg:
                out.append(f"\x1b[48;{bg}m")
                last_bg = bg
            if fg == bg:
                out.append(" ")
                continue
            if fg != last_fg:
                out.append(f"\x1b[38;{fg}m")
                last_fg = fg
            out.append("▀")
        if self.mode != ASCII:
            out.append("\x1b[0m")
        return "".join(out)


def snapshot_text(image, mode):
    """One picture as plain lines, with no cursor movement, for logs and pipes."""
    lines = []
    for row in range(0, image.shape[0] - 1, 2):
        line = Encoder(mode).encode(image[row : row + 2])
        line = re.sub(r"\x1b\[[0-9;]*H", "", line)
        lines.append(line.rstrip() if mode == ASCII else line)
    return "\n".join(lines) + "\n"


KEY_NAMES = {"A": "up", "B": "down", "C": "right", "D": "left"}
SEQUENCE = re.compile(r"\x1b(?:\[<(\d+);(\d+);(\d+)([Mm])|[\[O]([A-D])|\[[0-9;?]*[ -/]*[@-~]|O.)")
PARTIAL = re.compile(r"\x1b(?:\[[<0-9;?]*|O)?$")


def parse_input(text):
    """Split raw input into events. Returns (events, text that is not complete yet).

    Events are ("key", name), ("press", x, y), ("drag", x, y), ("release", x, y)
    and ("wheel", +1 or -1).
    """
    events, i = [], 0
    while i < len(text):
        if text[i] != "\x1b":
            events.append(("key", text[i]))
            i += 1
            continue
        found = SEQUENCE.match(text, i)
        if found:
            i = found.end()
            code, x, y, kind, arrow = found.groups()
            if arrow:
                events.append(("key", KEY_NAMES[arrow]))
            elif code is not None:
                code = int(code)
                if code & 64:
                    events.append(("wheel", -1 if code & 1 else 1))
                elif kind == "m":
                    events.append(("release", int(x), int(y)))
                else:
                    events.append(("drag" if code & 32 else "press", int(x), int(y)))
        elif PARTIAL.match(text, i):
            return events, text[i:]
        else:
            i += 1
    return events, ""


ENTER = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?1002h\x1b[?1006h\x1b[2J"
LEAVE = "\x1b[?2026l\x1b[?1006l\x1b[?1002l\x1b[?7h\x1b[0m\x1b[?25h\x1b[?1049l"


class Terminal:
    """Full screen mode. Leaving the `with` block always puts the terminal back."""

    def __init__(self, stdin=None, stdout=None):
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        self._saved = None
        self._rest = ""

    def is_usable(self):
        try:
            return self.stdin.isatty() and self.stdout.isatty()
        except ValueError:
            return False

    def __enter__(self):
        fd = self.stdin.fileno()
        self._saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        # Ctrl+Z would leave the shell inside the full screen view, so turn it off.
        mode = termios.tcgetattr(fd)
        mode[6][termios.VSUSP] = b"\x00"
        # Ctrl+C normally drops text that is still waiting, which can cut a code in half.
        mode[3] |= termios.NOFLSH
        termios.tcsetattr(fd, termios.TCSANOW, mode)
        self.write(ENTER)
        return self

    def __exit__(self, *_):
        if self._saved is None:
            return
        saved, self._saved = self._saved, None
        try:
            self.write(LEAVE)
        except OSError:
            pass  # the terminal window is already gone
        try:
            termios.tcsetattr(self.stdin.fileno(), termios.TCSAFLUSH, saved)
        except termios.error:
            pass

    def size(self):
        size = shutil.get_terminal_size()
        try:
            size = os.get_terminal_size(self.stdout.fileno())
        except OSError:
            pass
        return size.columns, size.lines

    def write(self, text):
        self.stdout.write(text)
        self.stdout.flush()

    def events(self):
        fd = self.stdin.fileno()
        text = self._rest
        while select.select([fd], [], [], 0)[0]:
            chunk = os.read(fd, 4096)
            if not chunk:
                raise EOFError("the terminal was closed")
            text += chunk.decode("utf-8", "replace")
        events, self._rest = parse_input(text)
        return events
