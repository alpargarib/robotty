# robotty

**See and push robots in your terminal.** Works over SSH, with no GPU, no display and no OpenGL.

![robotty showing a small orange robot, a Unitree Go2, a Unitree G1 and a fruit fly in a terminal](docs/demo.gif)

```
uvx --from git+https://github.com/alpargarib/robotty robotty
```

No uv? `pip install git+https://github.com/alpargarib/robotty`, then run `robotty`. You need Python 3.11 or newer on macOS or Linux.

## Use it

```
robotty                    a small built-in robot, no download
robotty go2                a robot by name, downloaded once
robotty my_robot.urdf      your own URDF or MuJoCo XML file
robotty list               all 30 robots you can use by name
robotty go2 --snapshot     print one picture and exit
```

| Key | What it does |
|---|---|
| drag, arrows | turn the camera |
| `+` `-`, wheel | zoom |
| `p` | push the robot |
| `space` `r` | pause, reset |
| `w` | move every joint through its whole range, one by one |
| `[` `]` `<` `>` | pick a joint and move it |
| `c` | show the collision shapes |
| `q` | quit |

## Watch your own simulation

Training on a machine you only reach over SSH? Add three lines to your MuJoCo loop:

```python
import mujoco, robotty

model = mujoco.MjModel.from_xml_path("robot.xml")
data = mujoco.MjData(model)

with robotty.Viewer(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
```

- Call `sync()` as often as you like. It draws at most 30 times a second and returns at once the rest of the time.
- Anything your script prints is kept while the view is open and shown when it closes. The last line stays visible in the status bar.
- The terminal is put back on exit, on Ctrl+C and after a crash.

## Check a URDF

`robotty my_robot.urdf`, then press `w`. Every joint moves through its limits in turn, and the moving part lights up, so a wrong axis or limit is easy to spot.

- `package://` paths are looked up next to the file and in `ROS_PACKAGE_PATH` and `AMENT_PREFIX_PATH`. ROS does not have to be installed.
- MuJoCo can't read `.dae` meshes. robotty uses an STL or OBJ with the same name if there is one. Otherwise it shows the collision shape and tells you.
- Turn xacro files into URDF first: `xacro robot.urdf.xacro > robot.urdf`.

## How it works

MuJoCo can shoot rays at a scene on the CPU. robotty sends at least one ray per pixel and one more towards the sun for the shadow, then colours the result with NumPy. Two pixels fit in one character using the half block `▀`, and only characters that changed are sent.

Measured on a MacBook with an M2 chip, in a 120 x 40 terminal, with the 30 per second limit lifted:

| Robot | Pictures a second |
|---|---|
| built-in robot | 61 |
| Unitree G1 | 55 |
| Unitree Go2 | 32 |

When drawing gets slow, for example in a very large window, robotty turns off edge smoothing first and then halves the resolution.

## Good to know

- **Colours:** SSH usually does not tell the other side that your terminal has full colour, so you get 256 colours. Use `--color truecolor` if your terminal supports it.
- **Slow connection:** `ssh -C` compresses the picture to about a fifth or less.
- **Robots fall over.** robotty holds each joint at its starting angle and does no balancing. Most robot dogs keep standing. Humanoids fall when you push them, and H1 and Cassie fall on their own.
- **Textures** are shown as one average colour.
- **Tested on** macOS with an M2 chip, locally and over SSH. Linux is covered by the automatic tests. Windows is not supported directly, and WSL is untested.

## Robots

The named robots come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and are downloaded the first time you use them. Each keeps its own licence, which `robotty list` shows. The built-in robot is part of this project.

## Help out

Bug reports are welcome, especially a URDF that does not load. To run the tests:

```
pip install -e ".[dev]"
python -m pytest
```

MIT licence.
