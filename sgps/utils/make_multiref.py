"""Build the multi-skill reference ensemble (MULTIGAIT_PLAN.md, D2).

Stacks the four verified per-skill references into one [M, T, nq]/[M, T, nv]
ensemble npz for Go2SampleAPG's multi-reference loader, y-shifting each
skill into its lane on the combined scene (the floor is an infinite plane
and every observation feature is body-frame/reference-relative, so lane
placement is invisible to the policy):

  member 0  trot    y -5  (obstacle-free lane)
  member 1  canter  y -7  (obstacle-free lane)
  member 2  crawl   y  0  (barrier at stock pose, spans y in [-3, +3])
  member 3  hurdle  y +7  (bar moved to y+7, spans y in [+4, +10])

Expert actions are NOT merged: the union BC warm start reads them from the
per-skill originals (the ensemble loader only consumes qpos/qvel).

Usage: python sgps/utils/make_multiref.py [out.npz] [members-csv]
  e.g. python sgps/utils/make_multiref.py \
      references/go2_multiskill_2ref.npz crawl,hurdle
"""
import sys

import numpy as np

ALL_MEMBERS = [  # (name, source npz, y shift) — lane layout is fixed
    ("trot", "references/go2_trot_online_1000f.npz", -5.0),
    ("canter", "references/go2_canter_online_1000f.npz", -7.0),
    ("crawl", "references/go2_crawl_online_1000f.npz", 0.0),
    ("hurdle", "references/go2_hurdle_online_1000f.npz", 7.0),
]
OUT = sys.argv[1] if len(sys.argv) > 1 else "references/go2_multiskill_4ref.npz"
_PICK = sys.argv[2].split(",") if len(sys.argv) > 2 else [m[0] for m in ALL_MEMBERS]
MEMBERS = [m for m in ALL_MEMBERS if m[0] in _PICK]
assert len(MEMBERS) == len(_PICK), f"unknown member in {_PICK}"

qpos_stack, qvel_stack = [], []
for name, path, dy in MEMBERS:
    with np.load(path) as ref:
        qpos = np.asarray(ref["qpos"]).copy()
        qvel = np.asarray(ref["qvel"]).copy()
    assert qpos.shape == (1000, 19) and qvel.shape == (1000, 18), (
        f"{name}: unexpected shapes {qpos.shape} {qvel.shape}"
    )
    qpos[:, 1] += dy  # lane shift; qvel is translation-invariant
    qpos_stack.append(qpos)
    qvel_stack.append(qvel)
    print(f"member {len(qpos_stack)-1} {name:>6}: y median "
          f"{np.median(qpos[:, 1]):+.2f}, x span "
          f"[{qpos[:, 0].min():.2f}, {qpos[:, 0].max():.2f}]")

qpos = np.stack(qpos_stack)
qvel = np.stack(qvel_stack)

# Lane-safety asserts: flat-gait lanes must clear both obstacles' y spans
# (barrier [-3, 3], bar [+4, +10]) by >= 1 m at all times.
for i, (name, _, _) in enumerate(MEMBERS):
    y = qpos[i, :, 1]
    if name in ("trot", "canter"):
        assert y.max() < -4.0, f"{name} lane intrudes on the barrier span"
    if name == "crawl":
        assert abs(y).max() < 2.0, f"crawl wanders too close to lane edges"
    if name == "hurdle":
        assert 5.0 < y.min() and y.max() < 9.0, "hurdle lane off its bar"

np.savez(OUT, qpos=qpos, qvel=qvel,
         member_names=np.array([m[0] for m in MEMBERS]))
print(f"wrote {OUT}: qpos {qpos.shape} qvel {qvel.shape} "
      f"(members: {[m[0] for m in MEMBERS]})")
