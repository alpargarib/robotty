import re

import numpy as np
import pytest

from robotty.screen import (
    ASCII, COLOR256, TRUECOLOR, Encoder, detect_color, parse_input, snapshot_text, to_256,
)  # fmt: skip


def picture(h=4, w=3, color=(10, 20, 30)):
    return np.full((h, w, 3), color, dtype=np.uint8)


def test_two_pixels_share_one_cell():
    image = picture(2, 1)
    image[0], image[1] = (255, 0, 0), (0, 0, 255)
    assert Encoder().encode(image) == "\x1b[1;1H\x1b[48;2;0;0;255m\x1b[38;2;255;0;0m▀\x1b[0m"


def test_only_changed_cells_are_sent():
    encoder, image = Encoder(), picture()
    assert encoder.encode(image).count(" ") == 6
    assert encoder.encode(image) == ""
    image[3, 2] = (200, 0, 0)
    update = encoder.encode(image)
    assert update.startswith("\x1b[2;3H") and update.count("▀") == 1


def test_slow_colour_drift_is_not_lost():
    encoder = Encoder(tolerance=3)
    encoder.encode(picture(color=(10, 10, 10)))
    sent = [encoder.encode(picture(color=(10 + i,) * 3)) != "" for i in range(1, 9)]
    assert sent == [False, False, False, True, False, False, False, True]


def test_resize_redraws_everything():
    encoder = Encoder()
    encoder.encode(picture(4, 3))
    assert encoder.encode(picture(6, 5)).count(" ") == 15


@pytest.mark.parametrize("rgb,index", [((255, 0, 0), 196), ((0, 0, 0), 16), ((128, 128, 128), 244)])
def test_256_palette(rgb, index):
    assert to_256(np.array([rgb])).tolist() == [index]


def test_ascii_has_no_colour_codes():
    text = snapshot_text(picture(4, 3, (255, 255, 255)), ASCII)
    assert text == "@@@\n@@@\n"


@pytest.mark.parametrize("mode", [TRUECOLOR, COLOR256])
def test_snapshot_never_moves_the_cursor(mode):
    text = snapshot_text(picture(6, 4), mode)
    assert text.count("\n") == 3 and not re.search(r"\x1b\[[0-9;]*H", text)


@pytest.mark.parametrize(
    "env,mode",
    [
        ({"COLORTERM": "truecolor", "TERM": "xterm"}, TRUECOLOR),
        ({"TERM": "xterm-kitty"}, TRUECOLOR),
        ({"TERM": "xterm-256color"}, COLOR256),
        ({"TERM": "dumb"}, ASCII),
        ({"TERM": "xterm-256color", "NO_COLOR": "1"}, ASCII),
        ({}, ASCII),
    ],
)
def test_colour_detection(env, mode):
    assert detect_color(env) == mode


def test_keys_arrows_and_mouse():
    text = "q\x1b[A\x1bOD\x1b[<0;5;7M\x1b[<32;6;7M\x1b[<0;6;7m\x1b[<64;1;1M\x1b[<65;1;1M"
    events, rest = parse_input(text)
    assert rest == ""
    assert events == [
        ("key", "q"), ("key", "up"), ("key", "left"), ("press", 5, 7), ("drag", 6, 7),
        ("release", 6, 7), ("wheel", 1), ("wheel", -1),
    ]  # fmt: skip


def test_split_sequence_waits_for_the_rest():
    events, rest = parse_input("p\x1b[<0;1")
    assert events == [("key", "p")] and rest == "\x1b[<0;1"
    assert parse_input(rest + "2;3M") == ([("press", 12, 3)], "")


def test_unknown_sequences_are_ignored():
    assert parse_input("\x1b[15~\x1b[1;5Cx") == ([("key", "x")], "")
