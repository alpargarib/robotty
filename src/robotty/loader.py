"""Finds and loads a robot: a URDF or MuJoCo file, or a known robot by name."""

import os
import shutil
import struct
import sys
import tempfile
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import mujoco

from . import catalog

MESH_TYPES = (".stl", ".obj", ".msh")


class LoadError(Exception):
    """A problem the user can act on. Shown without a traceback."""


@dataclass
class Loaded:
    model: mujoco.MjModel
    name: str
    warnings: list = field(default_factory=list)
    controller: object = None


def load(target=None):
    if target is None:
        from . import builtin

        return Loaded(builtin.model(), "robotty", controller=builtin.walk)
    path = Path(target).expanduser()
    if path.is_dir():
        raise LoadError(f"{target} is a folder. Give me the .urdf or .xml file inside it.")
    if path.is_file():
        return load_file(path)
    if path.suffix or len(path.parts) > 1:
        raise LoadError(f"I can't find the file {target}")
    folder = catalog.find(target)
    if folder is None:
        close = catalog.suggest(target)
        hint = f" Did you mean {close}?" if close else ""
        raise LoadError(f"I don't know a robot called {target}.{hint} Try: robotty list")
    loaded = load_file(fetch(folder))
    loaded.name = target
    return loaded


def load_file(path):
    path = Path(path)
    if path.suffix == ".xacro":
        raise LoadError(
            f"{path.name} is a xacro file. Turn it into a URDF first:\n"
            f"  xacro {path} > robot.urdf\n  robotty robot.urdf"
        )
    warnings = []
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, UnicodeDecodeError) as error:
        raise LoadError(f"{path.name} is not valid XML: {error}") from error
    try:
        if root.tag == "robot":
            model = _load_urdf(root, path, warnings)
        elif root.tag == "mujoco":
            model = mujoco.MjModel.from_xml_path(str(path))
        else:
            raise LoadError(
                f"{path.name} starts with <{root.tag}>. robotty reads URDF (<robot>) "
                "and MuJoCo (<mujoco>) files."
            )
    except ValueError as error:
        raise LoadError(f"MuJoCo could not load {path.name}:\n  {error}") from error
    return Loaded(model, path.stem, warnings)


# URDF


def _load_urdf(root, path, warnings):
    extension = root.find("mujoco")
    if extension is None:
        extension = ET.SubElement(root, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    for key, value in {
        "strippath": "false",
        "discardvisual": "false",
        "fusestatic": "false",
        "balanceinertia": "true",
        "boundmass": "1e-6",
        "boundinertia": "1e-9",
    }.items():
        if key not in compiler.attrib:
            compiler.set(key, value)

    assets, names, problems = {}, {}, []
    for link in root.iter("link"):
        for kind in ("visual", "collision"):
            for shape in link.findall(kind):
                mesh = shape.find("geometry/mesh")
                if mesh is None:
                    continue
                wanted = mesh.get("filename", "")
                found = find_mesh(wanted, path)
                if found is None:
                    problems.append(wanted)
                    link.remove(shape)
                    continue
                key = (found, mesh.get("scale"))
                if key not in names:
                    # Visual and collision meshes often share a file name, so number them.
                    names[key] = f"{len(names)}_{found.stem}{found.suffix.lower()}"
                    assets[names[key]] = read_mesh(found)
                mesh.set("filename", names[key])
    if problems:
        shown = "\n".join(f"  {p}" for p in sorted(set(problems))[:5])
        text = f"left out {len(problems)} mesh(es) that are missing or not STL/OBJ:\n{shown}"
        if not any(True for link in root.iter("link") for _ in link.iter("geometry")):
            raise LoadError(f"There is nothing to show in {path.name}. I {text}")
        warnings.append(text)

    xml = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml, assets)
    _separate_collision(model)
    return model


def _separate_collision(model):
    """MuJoCo puts URDF visuals in group 1 and collision shapes in group 0.

    Move collision shapes to group 3, the usual place for them, unless the body
    has nothing else to show.
    """
    has_visual = set(model.geom_bodyid[model.geom_group == 1].tolist())
    for g in range(model.ngeom):
        if model.geom_group[g] == 0 and int(model.geom_bodyid[g]) in has_visual:
            model.geom_group[g] = 3


def find_mesh(name, urdf):
    """Turn a URDF mesh name into a file that MuJoCo can read, or None."""
    for candidate in _mesh_places(name, urdf):
        if candidate.suffix.lower() in MESH_TYPES:
            if candidate.is_file():
                return candidate.resolve()
            continue
        for suffix in (".stl", ".STL", ".obj"):
            if candidate.with_suffix(suffix).is_file():
                return candidate.with_suffix(suffix).resolve()
    return None


def _mesh_places(name, urdf):
    folder = urdf.resolve().parent
    if not name.startswith(("package://", "model://")):
        name = name.removeprefix("file://")
        yield folder / name  # an absolute name replaces the folder
        return
    package, _, rest = name.split("://", 1)[1].partition("/")
    for parent in (folder, *folder.parents):
        if parent.name == package:
            yield parent / rest
        yield parent / package / rest
        if (parent / "package.xml").is_file():
            yield parent / rest
    for variable, inside in (("ROS_PACKAGE_PATH", ""), ("AMENT_PREFIX_PATH", "share")):
        for base in filter(None, os.environ.get(variable, "").split(os.pathsep)):
            yield Path(base) / inside / package / rest


def read_mesh(path):
    content = path.read_bytes()
    if path.suffix.lower() == ".stl" and content.lstrip()[:5] == b"solid":
        count = struct.unpack_from("<I", content, 80)[0] if len(content) >= 84 else -1
        if len(content) != 84 + 50 * count:
            return _binary_stl(content)
    return content


def _binary_stl(content):
    """MuJoCo only reads binary STL files, so convert text ones."""
    numbers = [
        tuple(map(float, line.split()[1:4]))
        for line in content.decode("ascii", "replace").splitlines()
        if line.strip().startswith("vertex")
    ]
    out = bytearray(80) + struct.pack("<I", len(numbers) // 3)
    for i in range(0, len(numbers) - 2, 3):
        out += struct.pack("<12fH", 0, 0, 0, *numbers[i], *numbers[i + 1], *numbers[i + 2], 0)
    return bytes(out)


# MuJoCo Menagerie


def cache_folder():
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "robotty" / catalog.COMMIT[:12]


def fetch(folder):
    """Download one Menagerie robot if needed. Returns the path of its scene file."""
    final = cache_folder() / folder
    if final.is_dir():
        return final / catalog.scene_name(folder)
    final.parent.mkdir(parents=True, exist_ok=True)
    # Work in a temporary folder, so a stopped download never looks complete.
    work = Path(tempfile.mkdtemp(prefix=f".{folder}-", dir=final.parent))
    try:
        _download_robot(folder, work)
        try:
            work.rename(final)
        except OSError:
            if not final.is_dir():  # another robotty may have finished first
                raise
    except urllib.error.HTTPError as error:
        raise LoadError(f"Could not download {folder}: {error}") from error
    except OSError as error:
        reason = getattr(error, "reason", error)
        raise LoadError(
            f"Could not download {folder}: {reason}\n"
            "Check the connection. Running robotty without a name needs no download."
        ) from error
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return final / catalog.scene_name(folder)


def _download_robot(folder, work):
    def get(name):
        path = PurePosixPath(os.path.normpath(name))
        if path.is_absolute() or ".." in path.parts:
            raise LoadError(f"{folder} asks for a file outside its own folder: {name}")
        goal = work / path
        goal.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{catalog.URL}/{folder}/{path}", timeout=30) as reply:
            goal.write_bytes(reply.read())
        return goal

    waiting, seen, files = [catalog.scene_name(folder), "LICENSE"], set(), set()
    mesh_dir = texture_dir = ""
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen.add(name)
        got = get(name)
        if got.suffix != ".xml":
            continue
        root = ET.parse(got).getroot()
        for compiler in root.iter("compiler"):
            both = compiler.get("assetdir")
            mesh_dir = compiler.get("meshdir", both) or mesh_dir
            texture_dir = compiler.get("texturedir", both) or texture_dir
        waiting += [i.get("file") for i in root.iter("include")]
        for tag in ("mesh", "hfield", "skin", "texture"):
            for item in root.iter(tag):
                for key, value in item.attrib.items():
                    if key.startswith("file"):
                        files.add((tag, value))
    names = {f"{texture_dir if tag == 'texture' else mesh_dir}/{f}".lstrip("/") for tag, f in files}
    show = sys.stderr.isatty()
    with ThreadPoolExecutor(12) as pool:
        for done, _ in enumerate(pool.map(get, sorted(names)), 1):
            if show:
                print(f"\rGetting {folder}: {done}/{len(names)} files", end="", file=sys.stderr)
    if show:
        print("\r\x1b[K", end="", file=sys.stderr)
