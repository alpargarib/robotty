"""The robotty command."""

import argparse
import os
import shutil
import sys

import numpy as np

from . import catalog, loader
from .screen import ASCII, COLOR256, TRUECOLOR, Terminal, detect_color, snapshot_text

EXAMPLES = """examples:
  robotty                    the built-in robot, no download
  robotty go2                a robot by name, downloaded once
  robotty my_robot.urdf      your own URDF or MuJoCo XML file
  robotty list               all robots you can use by name
  robotty go2 --snapshot     print one picture and exit
"""


def size(text):
    try:
        cols, rows = (int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("use columns x rows, like 100x30") from None
    if not (4 <= cols <= 1000 and 2 <= rows <= 500):
        raise argparse.ArgumentTypeError("use at least 4x2 and at most 1000x500")
    return cols, rows


def build_parser():
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="robotty",
        description="See and push robots in your terminal.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("robot", nargs="?", help="a robot name, a .urdf or .xml file, or: list")
    parser.add_argument("--snapshot", action="store_true", help="print one picture and exit")
    parser.add_argument("--size", type=size, help="snapshot size in characters, like 100x30")
    parser.add_argument("--azimuth", type=float, help="snapshot camera direction in degrees")
    parser.add_argument("--elevation", type=float, help="snapshot camera height in degrees")
    parser.add_argument(
        "--color", choices=(TRUECOLOR, COLOR256, ASCII), help="default: ask the terminal"
    )
    parser.add_argument("--fps", type=int, default=30, help="most pictures per second (30)")
    parser.add_argument("--version", action="version", version=f"robotty {__version__}")
    return parser


def print_list():
    print("Use any of these names, for example: robotty go2\n")
    for name, (_, about, licence, megabytes) in catalog.ROBOTS.items():
        print(f"  {name:<11}{about:<34}{megabytes:>4} MB   {licence}")
    print(
        "\nModels come from MuJoCo Menagerie and are downloaded once to\n"
        f"{loader.cache_folder()}. Each keeps its own licence."
    )


def snapshot(loaded, args):
    from .camera import Camera, robot_bounds
    from .render import Renderer
    from .sim import Simulation

    data = Simulation(loaded.model, loaded.controller).data
    camera = Camera.for_model(loaded.model, data)
    camera.orbit(
        0 if args.azimuth is None else args.azimuth - camera.azimuth,
        0 if args.elevation is None else args.elevation - camera.elevation,
    )
    cols, rows = args.size or shutil.get_terminal_size((100, 32))
    if not args.size:
        rows = max(rows - 1, 2)
    renderer = Renderer(loaded.model)
    if not renderer.is_plane.any():
        low, high = robot_bounds(loaded.model, data)
        renderer.floor_height = float(low[2] - 0.001 * np.linalg.norm(high - low))
    image = renderer.render(data, camera, cols, rows * 2)
    renderer.close()
    sys.stdout.write(snapshot_text(image, args.color or detect_color(os.environ)))
    sys.stdout.flush()


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.robot == "list":
        print_list()
        return 0
    try:
        if not args.snapshot and not Terminal().is_usable():
            raise loader.LoadError(
                "The live view needs a terminal. Use --snapshot to print one picture."
            )
        loaded = loader.load(args.robot)
    except loader.LoadError as error:
        print(f"robotty: {error}", file=sys.stderr)
        return 1
    if args.snapshot:
        snapshot(loaded, args)
    else:
        from .viewer import run

        run(loaded, color=args.color, fps=max(1, min(args.fps, 120)))
    for warning in loaded.warnings:
        print(f"robotty: {warning}", file=sys.stderr)
    return 0


def entry():
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
