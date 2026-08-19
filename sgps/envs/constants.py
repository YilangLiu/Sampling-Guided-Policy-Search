"""Constants for the vendored Go2 environment stack.

The XML scenes and mesh assets live inside the package (sgps/envs/xmls);
they were extracted from the mujoco_playground fork and originally derive
from MuJoCo Menagerie's unitree_go2 (BSD-3-Clause) plus project-specific
scenes (sampling rough terrain).
"""

from etils import epath

ROOT_PATH = epath.Path(__file__).parent

# "flat" terrain: collision-free scene used by all trot/seq-jump references.
MJX_XML_PATH = ROOT_PATH / "xmls" / "scene_mjx_collision_free.xml"

# Go2SampleAPG-specific rough scene: feet-only robot + hfield, but with the
# flat scene's home keyframe (action_loc / reference compatibility).
SAMPLE_ROUGH_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_mjx_sample_rough_terrain.xml"

# Hurdle scene: standard plant + torso collision box + a low bar across the
# track (scene_mjx_sample_hurdle.xml documents the bar geometry).
SAMPLE_HURDLE_XML = ROOT_PATH / "xmls" / "scene_mjx_sample_hurdle.xml"

# Crawl scene: same plant as hurdle, but the obstacle is an overhead lintel
# (underside z=0.30) the robot must crouch beneath (scene_mjx_sample_crawl.xml
# documents the geometry).
SAMPLE_CRAWL_XML = ROOT_PATH / "xmls" / "scene_mjx_sample_crawl.xml"

# Multi-skill lane scene: crawl plant with BOTH obstacles in y-lanes
# (barrier at y 0, bar at y +7; scene_mjx_sample_multiskill.xml documents
# the lane layout, sgps/utils/make_multiref.py the matching references).
SAMPLE_MULTISKILL_XML = ROOT_PATH / "xmls" / "scene_mjx_sample_multiskill.xml"

# Unitree H1 humanoid (vendored from dial-mpc, see h1_walk_real_feet.xml):
# flat-floor scene for humanoid reference generation and tracking training.
H1_FLAT_XML = ROOT_PATH / "xmls" / "scene_mjx_h1_flat.xml"

H1_FEET_GEOMS = ["left_foot_geom", "right_foot_geom"]
H1_FEET_SITES = ["left_foot", "right_foot"]
H1_ROOT_BODY = "pelvis"

# Unitree G1 humanoid (29-DoF restricted, vendored from mujoco_playground +
# menagerie meshes, see g1_restricted.xml): the flagship humanoid plant.
G1_FLAT_XML = ROOT_PATH / "xmls" / "scene_mjx_g1_flat.xml"

# Push-crate scene: G1 plant + a slide-joint crate with hand/body contact
# pairs (scene_mjx_g1_crate.xml documents the geometry).
G1_CRATE_XML = ROOT_PATH / "xmls" / "scene_mjx_g1_crate.xml"

G1_FEET_GEOMS = ["left_foot", "right_foot"]
G1_FEET_SITES = ["left_foot", "right_foot"]
G1_ROOT_BODY = "pelvis"

FEET_GEOMS = [
    "FR",
    "FL",
    "RR",
    "RL",
]

FEET_SITES = [
    "FR",
    "FL",
    "RR",
    "RL",
]

FEET_POS_SENSOR = [f"{site}_pos" for site in FEET_SITES]

ROOT_BODY = "base"

UPVECTOR_SENSOR = "upvector"
GLOBAL_LINVEL_SENSOR = "global_linvel"
GLOBAL_ANGVEL_SENSOR = "global_angvel"
LOCAL_LINVEL_SENSOR = "local_linvel"
ACCELEROMETER_SENSOR = "accelerometer"
GYRO_SENSOR = "gyro"
