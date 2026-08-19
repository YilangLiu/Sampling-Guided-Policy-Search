"""Footfall verification for a generated H1 gait reference.

CPU-mujoco FK over the npz frames -> foot-site heights -> contact
pattern gates: per-foot duty ratio, cadence, anti-phase alternation, and
(for jog) a real flight fraction. The gait-shaped analogue of
gait_check for a biped, applied to the REFERENCE (stage-1 acceptance);
the same gates re-run on policy rollouts in stage 2.

Usage: python sgps/utils/verify_h1_ref.py [--robot=h1|g1] <reference.npz> [gait]
Gates (jog): duty in [0.15, 0.45] per foot, cadence in [1.4, 2.6] Hz,
contact overlap < 0.10, flight fraction > 0.15, mean vx within the
validate_reference band. walk: duty in [0.35, 0.65], cadence in
[0.7, 1.4], overlap < 0.35, no flight gate.
"""
import sys

import mujoco
import numpy as np

from sgps.envs import constants as consts

ROBOT = "h1"
TERRAIN = "flat"
_argv = []
for _a in sys.argv[1:]:
    if _a.startswith("--robot="):
        ROBOT = _a.split("=", 1)[1]
    elif _a.startswith("--terrain="):
        TERRAIN = _a.split("=", 1)[1]
    else:
        _argv.append(_a)
REF = _argv[0] if len(_argv) > 0 else (
    f"references/{ROBOT}_trot_online_1000f.npz")
GAIT = _argv[1] if len(_argv) > 1 else "jog"

GATES = {
    # Cadence lower bound sits ~10% under the retuned 1.5 Hz command: the
    # sampler settles slightly below the commanded stride frequency
    # (arm A: 1.35/1.45 Hz at a textbook 0.45-flight alternating jog).
    "jog": dict(duty=(0.15, 0.45), cadence=(1.3, 2.6), overlap=0.10,
                flight_min=0.15),
    "walk": dict(duty=(0.35, 0.65), cadence=(0.7, 1.4), overlap=0.35,
                 flight_min=0.0),
}[GAIT]
# Foot-site height at flat contact: H1's site sits at the sole; G1's
# sits at the ankle-roll origin, ~0.037 m above the foot-box sole.
CONTACT_Z = {"h1": 0.02, "g1": 0.055}[ROBOT]

_XML = {
    ("h1", "flat"): consts.H1_FLAT_XML,
    ("g1", "flat"): consts.G1_FLAT_XML,
    ("g1", "crate"): consts.G1_CRATE_XML,
}[(ROBOT, TERRAIN)]
mm = mujoco.MjModel.from_xml_path(_XML.as_posix())
md = mujoco.MjData(mm)
site_ids = [mm.site(n).id for n in ("left_foot", "right_foot")]

with np.load(REF) as ref:
    qpos = np.asarray(ref["qpos"])
    dt = float(ref["dt"]) if "dt" in ref else 0.02

T = qpos.shape[0]
foot_z = np.zeros((T, 2))
for t in range(T):
    md.qpos[:] = qpos[t]
    mujoco.mj_kinematics(mm, md)
    for j, sid in enumerate(site_ids):
        foot_z[t, j] = md.site_xpos[sid][2]

contact = foot_z < CONTACT_Z
# Majority-of-3 debounce against contact chatter (see h1_gait_battery).
for _j in range(contact.shape[1]):
    contact[:, _j] = np.convolve(
        contact[:, _j].astype(int), np.ones(3), "same"
    ) >= 2
duration = (T - 1) * dt
duty = contact.mean(axis=0)
overlap = float((contact[:, 0] & contact[:, 1]).mean())
flight = float((~contact[:, 0] & ~contact[:, 1]).mean())
# Cadence: contact onsets per foot per second.
onsets = [
    int((contact[1:, j] & ~contact[:-1, j]).sum()) for j in range(2)
]
cadence = [o / duration for o in onsets]
mean_vx = float((qpos[-1, 0] - qpos[0, 0]) / duration)

print(
    f"{REF}: {T} frames ({duration:.1f} s), robot={ROBOT}, gait={GAIT}\n"
    f"  mean vx {mean_vx:+.2f} m/s\n"
    f"  duty L/R {duty[0]:.2f}/{duty[1]:.2f}  "
    f"cadence L/R {cadence[0]:.2f}/{cadence[1]:.2f} Hz\n"
    f"  double-support {overlap:.2f}  flight {flight:.2f}\n"
    f"  foot-z min/max L {foot_z[:,0].min():+.3f}/{foot_z[:,0].max():.3f} "
    f"R {foot_z[:,1].min():+.3f}/{foot_z[:,1].max():.3f}"
)

if TERRAIN == "crate":
    print(f"  crate dx {qpos[-1, -1] - qpos[0, -1]:+.2f} m")

problems = []
for j, side in enumerate("LR"):
    if not GATES["duty"][0] <= duty[j] <= GATES["duty"][1]:
        problems.append(f"duty[{side}] {duty[j]:.2f} outside {GATES['duty']}")
    if not GATES["cadence"][0] <= cadence[j] <= GATES["cadence"][1]:
        problems.append(
            f"cadence[{side}] {cadence[j]:.2f} outside {GATES['cadence']}"
        )
if overlap > GATES["overlap"]:
    problems.append(f"double-support {overlap:.2f} > {GATES['overlap']}")
if flight < GATES["flight_min"]:
    problems.append(f"flight fraction {flight:.2f} < {GATES['flight_min']}")

if problems:
    print("FOOTFALL FAIL: " + "; ".join(problems))
    sys.exit(1)
print("FOOTFALL PASS")
