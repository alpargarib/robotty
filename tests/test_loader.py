import struct
import urllib.error

import pytest

from robotty import catalog, loader
from robotty.cli import main
from robotty.loader import LoadError, load

TRIANGLES = [((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 1, 0), (0, 0, 1)),
             ((0, 0, 0), (0, 0, 1), (1, 0, 0)), ((1, 0, 0), (0, 0, 1), (0, 1, 0))]  # fmt: skip


def binary_stl():
    out = bytes(80) + struct.pack("<I", len(TRIANGLES))
    for a, b, c in TRIANGLES:
        out += struct.pack("<12fH", 0, 0, 0, *a, *b, *c, 0)
    return out


def text_stl():
    faces = "".join(
        "facet normal 0 0 0\nouter loop\n"
        + "".join(f"vertex {x} {y} {z}\n" for x, y, z in face)
        + "endloop\nendfacet\n"
        for face in TRIANGLES
    )
    return f"solid thing\n{faces}endsolid thing\n".encode()


def link(name, visual=None, collision=None, mass=1):
    def shape(kind, mesh):
        inner = f'<mesh filename="{mesh}"/>' if mesh != "box" else '<box size="1 1 1"/>'
        return f"<{kind}><geometry>{inner}</geometry></{kind}>" if mesh else ""

    inertia = f'<inertial><mass value="{mass}"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>'
    return f'<link name="{name}">{inertia}{shape("visual", visual)}{shape("collision", collision)}</link>'


def robot(tmp_path, *links, folder="arm_description/urdf"):
    joints = "".join(
        f'<joint name="j{i}" type="revolute"><parent link="base"/><child link="l{i}"/>'
        '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
        for i in range(1, len(links))
    )
    path = tmp_path / folder / "arm.urdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'<robot name="arm">{"".join(links)}{joints}</robot>')
    meshes = tmp_path / "arm_description/meshes"
    for kind in ("visual", "collision"):
        (meshes / kind).mkdir(parents=True, exist_ok=True)
        (meshes / kind / "part.stl").write_bytes(binary_stl())
    return path


def test_urdf_with_package_paths_and_repeated_file_names(tmp_path):
    base = "package://arm_description/meshes"
    part = (f"{base}/visual/part.stl", f"{base}/collision/part.stl")
    loaded = load(str(robot(tmp_path, link("base", *part), link("l1", *part))))
    assert loaded.model.nmesh >= 1 and loaded.model.njnt == 1 and not loaded.warnings
    assert sorted(loaded.model.geom_group.tolist()) == [1, 1, 3, 3]


def test_package_found_through_ros_environment(tmp_path, monkeypatch):
    path = robot(tmp_path / "a", link("base", "package://other/m/part.stl"))
    share = tmp_path / "install/share/other/m"
    share.mkdir(parents=True)
    (share / "part.stl").write_bytes(binary_stl())
    with pytest.raises(LoadError, match="nothing to show"):
        load(str(path))
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "install"))
    assert load(str(path)).model.nmesh == 1


def test_dae_visual_falls_back_to_the_collision_shape(tmp_path):
    path = robot(tmp_path, link("base", "missing.dae", "box"))
    loaded = load(str(path))
    assert loaded.model.geom_group.tolist() == [0]  # collision shape stays visible
    assert "missing.dae" in loaded.warnings[0]


def test_dae_uses_an_stl_with_the_same_name(tmp_path):
    loaded = load(str(robot(tmp_path, link("base", "../meshes/visual/part.dae"))))
    assert loaded.model.nmesh == 1 and not loaded.warnings


def test_text_stl_is_converted(tmp_path):
    path = robot(tmp_path, link("base", "../meshes/visual/part.stl"))
    (tmp_path / "arm_description/meshes/visual/part.stl").write_bytes(text_stl())
    assert load(str(path)).model.nmeshface == 4


def test_link_without_mass_loads(tmp_path):
    path = robot(tmp_path, link("base", "box"), link("l1", "box", mass=0))
    assert load(str(path)).model.njnt == 1


@pytest.mark.parametrize(
    "name,content,message",
    [
        ("a.xacro", "<robot/>", "xacro file"),
        ("a.urdf", "<robot", "not valid XML"),
        ("a.sdf", "<sdf/>", "starts with <sdf>"),
        ("a.xml", "<mujoco><worldbody><geom/></worldbody></mujoco>", "could not load"),
    ],
)
def test_bad_files_get_a_clear_message(tmp_path, name, content, message):
    (tmp_path / name).write_text(content)
    with pytest.raises(LoadError, match=message):
        load(str(tmp_path / name))


def test_unknown_names(tmp_path):
    with pytest.raises(LoadError, match="Did you mean go2"):
        load("go22")
    with pytest.raises(LoadError, match="can't find the file"):
        load("nothing/here.urdf")
    with pytest.raises(LoadError, match="is a folder"):
        load(str(tmp_path))


@pytest.fixture
def menagerie(tmp_path, monkeypatch):
    """A small local copy of the Menagerie layout, served through file:// links."""
    source = tmp_path / "source/bot"
    (source / "assets").mkdir(parents=True)
    (source / "LICENSE").write_text("MIT")
    (source / "scene.xml").write_text('<mujoco><include file="bot.xml"/></mujoco>')
    (source / "bot.xml").write_text(
        '<mujoco><compiler meshdir="assets"/><asset><mesh name="p" file="part.stl"/></asset>'
        '<worldbody><geom type="mesh" mesh="p"/></worldbody></mujoco>'
    )
    (source / "assets/part.stl").write_bytes(binary_stl())
    monkeypatch.setattr(catalog, "URL", (tmp_path / "source").as_uri())
    monkeypatch.setitem(catalog.ROBOTS, "bot", ("bot", "A test robot", "MIT", 1))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return source


def test_named_robot_is_downloaded_once(menagerie, monkeypatch):
    assert load("bot").model.nmesh == 1
    assert (loader.cache_folder() / "bot/LICENSE").read_text() == "MIT"
    monkeypatch.setattr(catalog, "URL", "file:///nowhere")
    assert load("bot").name == "bot"


def test_broken_download_leaves_nothing_behind(menagerie):
    (menagerie / "assets/part.stl").rename(menagerie / "gone")
    with pytest.raises(LoadError, match="Could not download"):
        load("bot")
    assert list(loader.cache_folder().iterdir()) == []
    (menagerie / "gone").rename(menagerie / "assets/part.stl")
    assert load("bot").model.nmesh == 1


def test_download_cannot_leave_its_folder(menagerie):
    (menagerie / "scene.xml").write_text('<mujoco><include file="../../evil.xml"/></mujoco>')
    with pytest.raises(LoadError, match="outside its own folder"):
        load("bot")


def test_offline(monkeypatch, tmp_path):
    def fail(*_, **__):
        raise urllib.error.URLError("no network")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(LoadError, match="Check the connection"):
        load("go2")


def test_command_line(capsys):
    assert main(["--snapshot", "--size", "40x10", "--color", "ascii"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 10
    assert main(["list"]) == 0
    assert "go2" in capsys.readouterr().out
    assert main(["nosuchrobot", "--snapshot"]) == 1
    assert "robotty list" in capsys.readouterr().err
    assert main([]) == 1  # pytest has no terminal
    assert "--snapshot" in capsys.readouterr().err
