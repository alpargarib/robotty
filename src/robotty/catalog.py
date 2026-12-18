"""Robots that can be loaded by name.

They come from MuJoCo Menagerie, at one fixed commit, and are downloaded when
first used. Each robot keeps its own licence, saved next to it in the cache.
"""

import difflib

COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{COMMIT}"

# short name: (Menagerie folder, description, licence, download in MB)
ROBOTS = {
    "go1": ("unitree_go1", "Unitree Go1 robot dog", "BSD-3-Clause", 10),
    "go2": ("unitree_go2", "Unitree Go2 robot dog", "BSD-3-Clause", 28),
    "a1": ("unitree_a1", "Unitree A1 robot dog", "BSD-3-Clause", 19),
    "anymal": ("anybotics_anymal_c", "ANYmal C robot dog", "BSD-3-Clause", 16),
    "spot": ("boston_dynamics_spot", "Boston Dynamics Spot", "BSD-3-Clause", 53),
    "barkour": ("google_barkour_vb", "Google Barkour robot dog", "Apache-2.0", 4),
    "g1": ("unitree_g1", "Unitree G1 humanoid", "BSD-3-Clause", 36),
    "h1": ("unitree_h1", "Unitree H1 humanoid", "BSD-3-Clause", 14),
    "t1": ("booster_t1", "Booster T1 humanoid", "Apache-2.0", 8),
    "op3": ("robotis_op3", "ROBOTIS OP3 small humanoid", "Apache-2.0", 47),
    "apollo": ("apptronik_apollo", "Apptronik Apollo humanoid", "Apache-2.0", 71),
    "talos": ("pal_talos", "PAL Talos humanoid", "Apache-2.0", 8),
    "cassie": ("agility_cassie", "Agility Cassie two legged robot", "MIT", 5),
    "panda": ("franka_emika_panda", "Franka Panda arm", "Apache-2.0", 34),
    "ur5e": ("universal_robots_ur5e", "Universal Robots UR5e arm", "BSD-3-Clause", 31),
    "iiwa": ("kuka_iiwa_14", "KUKA iiwa 14 arm", "BSD-3-Clause", 5),
    "gen3": ("kinova_gen3", "Kinova Gen3 arm", "BSD-3-Clause", 6),
    "xarm7": ("ufactory_xarm7", "UFACTORY xArm7 arm", "BSD-3-Clause", 5),
    "so100": ("trs_so_arm100", "SO-ARM100 low cost arm", "Apache-2.0", 3),
    "so101": ("robotstudio_so101", "SO-101 low cost arm", "Apache-2.0", 18),
    "aloha": ("aloha", "ALOHA 2 two arm table", "BSD-3-Clause", 16),
    "shadow": ("shadow_hand", "Shadow Dexterous Hand", "Apache-2.0", 4),
    "allegro": ("wonik_allegro", "Allegro Hand", "BSD-2-Clause", 2),
    "leap": ("leap_hand", "LEAP Hand", "MIT", 15),
    "crazyflie": ("bitcraze_crazyflie_2", "Crazyflie 2 small drone", "MIT", 1),
    "skydio": ("skydio_x2", "Skydio X2 drone", "Apache-2.0", 1),
    "tiago": ("pal_tiago", "PAL TIAGo wheeled robot", "Apache-2.0", 5),
    "stretch": ("hello_robot_stretch_3", "Hello Robot Stretch 3", "Apache-2.0", 80),
    "soccer": ("robot_soccer_kit", "Robot Soccer Kit", "MIT", 6),
    "fly": ("flybody", "Fruit fly", "Apache-2.0", 140),
}

# Robots whose main file is not called scene.xml
SCENES = {
    "pal_talos": "scene_position.xml",
    "shadow_hand": "scene_right.xml",
    "wonik_allegro": "scene_right.xml",
    "leap_hand": "scene_right.xml",
    "pal_tiago": "scene_position.xml",
}


def find(name):
    """The Menagerie folder for a short name or a full folder name."""
    name = name.lower().replace("-", "_")
    if name in ROBOTS:
        return ROBOTS[name][0]
    folders = {robot[0] for robot in ROBOTS.values()}
    return name if name in folders else None


def suggest(name):
    close = difflib.get_close_matches(name.lower(), ROBOTS, 1)
    return close[0] if close else None


def scene_name(folder):
    return SCENES.get(folder, "scene.xml")
