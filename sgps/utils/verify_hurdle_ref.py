"""Verification for a hurdle-gallop reference (or policy rollout) npz.

CPU-only. Gates: (1) rotary-gallop footfall away from the jump window,
(2) hurdle clearance — every foot above bar top whenever its x is over the
bar footprint, belly (base z - torso box half-height) above the bar when
the torso crosses, (3) keeps galloping after landing.

Usage: python sgps/utils/verify_hurdle_ref.py <trajectory.npz>
Bar geometry must match scene_mjx_sample_hurdle.xml.
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MUJOCO_GL", "egl")

import sys
import numpy as np
import mujoco

BAR_X0, BAR_X1, BAR_TOP = 1.97, 2.03, 0.10
FOOT_R = 0.0175
TORSO_HALF_Z = 0.057
WIN_X0, WIN_X1 = 1.75, 2.25

REF = sys.argv[1]
ref = np.load(REF)
qpos = ref["qpos"]
dt = float(ref["dt"])
T = qpos.shape[0]
print(f"frames={T}  dt={dt:.3f}  duration={T * dt:.1f} s")
print(f"vx mean={(qpos[-1, 0] - qpos[0, 0]) / ((T - 1) * dt):.3f} m/s  "
      f"dx={qpos[-1, 0] - qpos[0, 0]:+.2f} m  dy={qpos[-1, 1] - qpos[0, 1]:+.2f} m")
print(f"base z: med={np.median(qpos[:, 2]):.3f}  min={qpos[:, 2].min():.3f}  "
      f"max={qpos[:, 2].max():.3f}   quat w min={qpos[:, 3].min():.3f}")
if "rewards" in ref:
    print(f"sampler reward: mean={ref['rewards'].mean():.3f}")

from sgps.envs import go2_sample_apg as _e
cfg = _e.default_config()
cfg["env"]["terrain"] = "hurdle"
env = _e.Go2SampleAPG(config=cfg)
m = env._mj_model
d = mujoco.MjData(m)
names = ["FL", "FR", "RL", "RR"]
site_ids = [m.site(f"{nm}_foot").id for nm in names]
feet = np.zeros((T, 4, 3))
for t in range(T):
    d.qpos[:] = qpos[t]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    feet[t] = d.site_xpos[site_ids]

# ---------------------------------------------------------- crossing at all
if qpos[:, 0].max() < BAR_X1 + 0.3:
    print(f"\nNEVER CROSSED: max base x {qpos[:, 0].max():.2f} < bar {BAR_X1}")
    print("HURDLE CHECK: FAIL")
    sys.exit(0)
cross_t = int(np.argmax(qpos[:, 0] > 2.0))
print(f"\nbase crosses bar center at frame {cross_t} (t={cross_t * dt:.2f} s)")

# ------------------------------------------------------------ (2) clearance
ok = True
for i, nm in enumerate(names):
    over = (feet[:, i, 0] > BAR_X0 - FOOT_R) & (feet[:, i, 0] < BAR_X1 + FOOT_R)
    if not over.any():
        print(f"  {nm}: never over the bar footprint (steps around it)")
        continue
    zmin = feet[over, i, 2].min()
    clear = zmin - FOOT_R > BAR_TOP - 0.005  # foot center vs top, 5 mm grace
    ok &= clear
    print(f"  {nm}: min z over bar {zmin:.3f} (center; sole {zmin - FOOT_R:.3f} "
          f"vs top {BAR_TOP}) {'clear' if clear else 'HITS BAR'}")
torso_over = (qpos[:, 0] > BAR_X0 - 0.19) & (qpos[:, 0] < BAR_X1 + 0.19)
belly_min = (qpos[torso_over, 2] - TORSO_HALF_Z).min()
belly_ok = belly_min > BAR_TOP - 0.005
ok &= belly_ok
print(f"  belly: min {belly_min:.3f} vs bar top {BAR_TOP} "
      f"{'clear' if belly_ok else 'HITS BAR'}")

# ------------------------------------- (1)+(3) gallop before/after the jump
stance = (feet[:, :, 2] < 0.03).astype(float)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def pair_report(s, label):
    front, rear = corr(s[:, 0], s[:, 1]), corr(s[:, 2], s[:, 3])
    crosses = [corr(s[:, i], s[:, j]) for i, j in ((0, 2), (0, 3), (1, 2), (1, 3))]
    good = front > 0.3 and rear > 0.3 and all(c < -0.1 for c in crosses)
    print(f"  {label}: front {front:+.2f} rear {rear:+.2f} "
          f"crosses {[round(c, 2) for c in crosses]} "
          f"{'gallop' if good else 'NOT GALLOP'}")
    return good


in_win = (qpos[:, 0] > WIN_X0) & (qpos[:, 0] < WIN_X1)
pre = stance[60:][~in_win[60:] & (qpos[60:, 0] < WIN_X0)]
post = stance[in_win.argmax():][~in_win[in_win.argmax():]
                                & (qpos[in_win.argmax():, 0] > WIN_X1)]
print("\nfootfall away from the jump window:")
g_pre = pair_report(pre, f"pre-bar  ({len(pre)} frames)")
g_post = pair_report(post, f"post-bar ({len(post)} frames)")
ok &= g_pre and g_post

# post-landing speed
post_mask = qpos[:, 0] > WIN_X1
if post_mask.sum() > 50:
    idx = np.nonzero(post_mask)[0]
    vx_post = (qpos[idx[-1], 0] - qpos[idx[0], 0]) / ((idx[-1] - idx[0]) * dt)
    print(f"post-bar vx: {vx_post:.3f} m/s over {(idx[-1]-idx[0])*dt:.1f} s")

print("\nHURDLE CHECK:", "PASS" if ok else "FAIL")
