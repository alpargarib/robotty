"""Records real robotty sessions and turns them into a GIF for the README.

Each scene starts a real shell in a pseudo terminal, types the command, sends the
keys, and keeps every byte that comes back with its time. The pictures are then
drawn from those bytes. Needs Pillow and ffmpeg.

    python tools/record.py docs/demo.gif
"""

import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
from fake_terminal import FakeTerminal  # noqa: E402

COLS, ROWS, CELL_W, CELL_H, RATE = 96, 30, 8, 16, 15
LEFT, RIGHT = "\x1b[D", "\x1b[C"
# (command, [(seconds to wait, keys to send), ...])
SCENES = [
    ("robotty", [(1.6, "+"), (0.1, "+"), (0.4, "")] + [(0.12, LEFT)] * 9 + [(0.5, "p"), (1.5, "p"), (1.6, "q")]),
    ("robotty go2", [(0.7, "")] + [(0.11, LEFT)] * 14 + [(0.4, "p"), (1.2, "q")]),
    ("robotty g1", [(0.9, "")] + [(0.11, RIGHT)] * 5 + [(0.2, "p"), (0.15, "p"), (2.0, "q")]),
    ("robotty fly", [(0.8, "+"), (0.1, "+")] + [(0.11, LEFT)] * 14 + [(0.8, "q")]),
]  # fmt: skip


def record(command, keys):
    folder = str(Path(sys.executable).parent)
    env = {"PATH": f"{folder}:{os.environ['PATH']}", "BASH_SILENCE_DEPRECATION_WARNING": "1",
           "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME", "")}  # fmt: skip
    terminal = FakeTerminal(["/usr/bin/env", "PS1=$ ", "/bin/sh"], COLS, ROWS, {k: v for k, v in env.items() if v})
    log, begin = [], time.monotonic()

    def collect(seconds, until=None):
        stop = time.monotonic() + seconds
        while (left := stop - time.monotonic()) > 0:
            if select.select([terminal.master], [], [], left)[0]:
                log.append((time.monotonic() - begin, os.read(terminal.master, 1 << 16)))
                if until and until in b"".join(b for _, b in log[-3:]):
                    return

    collect(0.4)
    for letter in command:
        terminal.send(letter)
        collect(0.045)
    collect(0.25)
    terminal.send("\n")
    collect(30, until=b"q quit")
    started = time.monotonic() - begin
    for wait, text in keys:
        collect(wait)
        ended = time.monotonic() - begin
        terminal.send(text)
    live = sum(len(b) for t, b in log if started < t < ended)
    print(f"{command}: first picture after {started - 0.65 - 0.045 * len(command):.1f} s, "
          f"{live / (ended - started) / 1e6:.2f} MB/s")  # fmt: skip
    terminal.close()
    return log, ended


def frames(log, end, screen):
    """The screen at fixed times, rebuilt from the recorded bytes."""
    data, taken = b"", 0
    for number in range(int(end * RATE)):
        while taken < len(log) and log[taken][0] <= number / RATE:
            data += log[taken][1]
            taken += 1
        # Only use complete pictures, like a terminal that supports synchronised output.
        begin, done = data.rfind(b"\x1b[?2026h"), data.rfind(b"\x1b[?2026l")
        cut = begin if begin > done else len(data)
        ready, data = data[:cut], data[cut:]
        screen.feed(ready.decode("utf-8", "replace"))
        yield screen


def draw(screen, font):
    image = Image.new("RGB", (COLS * CELL_W, ROWS * CELL_H), (13, 15, 22))
    pen = ImageDraw.Draw(image)
    for row in range(ROWS):
        for col in range(COLS):
            char, x, y = screen.chars[row, col], col * CELL_W, row * CELL_H
            back = tuple(int(v) for v in screen.bgs[row, col])
            if back != (0, 0, 0):
                pen.rectangle((x, y, x + CELL_W - 1, y + CELL_H - 1), fill=back)
            front = tuple(int(v) for v in screen.fgs[row, col])
            if char == "▀":
                pen.rectangle((x, y, x + CELL_W - 1, y + CELL_H // 2 - 1), fill=front)
            elif char != " ":
                pen.text((x, y), str(char), font=font, fill=front if any(front) else (200, 200, 200))
    return image


def main(goal):
    from fake_terminal import Screen

    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
    count = 0
    with tempfile.TemporaryDirectory() as folder:
        for command, keys in SCENES:
            log, end = record(command, keys)
            for screen in frames(log, end, Screen(COLS, ROWS)):
                draw(screen, font).save(f"{folder}/{count:05}.png", compress_level=1)
                count += 1
        colors = "split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-framerate", str(RATE), "-i", f"{folder}/%05d.png",
             "-filter_complex", colors, goal], check=True,
        )  # fmt: skip
    print(f"{goal}: {count} pictures, {os.path.getsize(goal) / 1e6:.1f} MB")


main(sys.argv[1])
