"""Verification for a crawl-under-barrier reference (or policy rollout) npz.

CPU-only. Gates: (1) trot footfall away from the crouch window, (2) barrier
clearance — the HIGHEST corner of the (tilted) torso collision box stays
below the lintel underside whenever the box overlaps the slab in x, (3) the
crouch actually happens (base drops in the window) and the body rises
again after, (4) keeps moving after the barrier.

Usage: python sgps/utils/verify_crawl_ref.py <trajectory.npz>
Geometry must match scene_mjx_sample_crawl.xml / go2_mjx_hurdle.xml.
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MUJOCO_GL", "egl")

import sys
import numpy as np
import mujoco

SLAB_X0, SLAB_X1, UNDERSIDE = 1.85, 2.15, 0.30
TORSO_HALF = np.array([0.1881, 0.04675, 0.057])
WIN_X0, WIN_X1 = 1.55, 2.45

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


def quat_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                    for sz in (-1, 1)]) * TORSO_HALF

# ---------------------------------------------------------- crossing at all
if qpos[:, 0].max() < SLAB_X1 + 0.3:
    print(f"\nNEVER CROSSED: max base x {qpos[:, 0].max():.2f} < slab exit {SLAB_X1}")
    print("CRAWL CHECK: FAIL")
    sys.exit(0)
cross_t = int(np.argmax(qpos[:, 0] > 2.0))
print(f"\nbase crosses barrier center at frame {cross_t} (t={cross_t * dt:.2f} s)")

# ---------------------------------------------- (2) clearance under the slab
ok = True
top_max, worst_t = -np.inf, -1
for t in range(T):
    x = qpos[t, 0]
    # torso box overlaps the slab footprint in x (any corner can overlap
    # while the center is up to a half-length away)
    if SLAB_X0 - TORSO_HALF[0] < x < SLAB_X1 + TORSO_HALF[0]:
        world = qpos[t, :3] + CORNERS @ quat_mat(qpos[t, 3:7]).T
        over = (world[:, 0] > SLAB_X0) & (world[:, 0] < SLAB_X1)
        if over.any():
            zt = world[over, 2].max()
            if zt > top_max:
                top_max, worst_t = zt, t
clear = top_max < UNDERSIDE + 0.005  # 5 mm soft-contact grace
ok &= clear
print(f"  torso top under slab: max {top_max:.3f} (frame {worst_t}) vs "
      f"underside {UNDERSIDE} {'clear' if clear else 'HITS BARRIER'}")

# ------------------------------------------------- (3) the crouch happens
in_win = (qpos[:, 0] > WIN_X0) & (qpos[:, 0] < WIN_X1)
pre_mask = (qpos[:, 0] < WIN_X0) & (np.arange(T) > 60)
post_mask = qpos[:, 0] > WIN_X1
z_win_min = qpos[in_win, 2].min() if in_win.any() else np.nan
z_pre = np.median(qpos[pre_mask, 2]) if pre_mask.sum() > 20 else np.nan
z_post = np.median(qpos[post_mask, 2]) if post_mask.sum() > 20 else np.nan
crouched = z_win_min < 0.24
rises = np.isnan(z_post) or z_post > 0.26
ok &= crouched and rises
print(f"  crouch: window min base z {z_win_min:.3f} (< 0.24: "
      f"{'yes' if crouched else 'NO — never lowered'})  "
      f"pre med {z_pre:.3f}  post med {z_post:.3f} "
      f"({'rises back' if rises else 'STAYS DOWN'})")

# ------------------------------------- (1)+(4) trot before/after the window
from sgps.envs import go2_sample_apg as _e
cfg = _e.default_config()
cfg["env"]["terrain"] = "crawl"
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
stance = (feet[:, :, 2] < 0.03).astype(float)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def pair_report(s, label):
    # Trot: diagonal pairs in phase, laterals/fronts anti-phase.
    diag1, diag2 = corr(s[:, 0], s[:, 3]), corr(s[:, 1], s[:, 2])
    antis = [corr(s[:, i], s[:, j]) for i, j in ((0, 1), (0, 2), (1, 3), (2, 3))]
    good = diag1 > 0.3 and diag2 > 0.3 and all(c < -0.1 for c in antis)
    print(f"  {label}: FL-RR {diag1:+.2f} FR-RL {diag2:+.2f} "
          f"antis {[round(c, 2) for c in antis]} "
          f"{'trot' if good else 'NOT TROT'}")
    return good


pre = stance[pre_mask]
post = stance[post_mask]
print("\nfootfall away from the crouch window:")
g_pre = pair_report(pre, f"pre-barrier  ({len(pre)} frames)")
g_post = pair_report(post, f"post-barrier ({len(post)} frames)")
ok &= g_pre and g_post

if post_mask.sum() > 50:
    idx = np.nonzero(post_mask)[0]
    vx_post = (qpos[idx[-1], 0] - qpos[idx[0], 0]) / ((idx[-1] - idx[0]) * dt)
    print(f"post-barrier vx: {vx_post:.3f} m/s over {(idx[-1]-idx[0])*dt:.1f} s")

print("\nCRAWL CHECK:", "PASS" if ok else "FAIL")
