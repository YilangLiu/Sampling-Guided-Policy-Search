"""Truncate a generated reference npz to a clean prefix.

For references whose trajectory is clean for T frames and degrades after
(e.g. a late stumble): keep frames [0, T) of qpos/qvel/rewards/actions.
The tracking env takes any reference length (l_cycle from the file); a
shorter reference just narrows the RSI start window to
[0, T - episode_length).

Usage: python sgps/utils/truncate_reference.py <in.npz> <frame> <out.npz>
"""
import sys

import numpy as np

IN, T, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]

d = dict(np.load(IN))
n_in = d["qpos"].shape[0]
assert 2 <= T <= n_in, (T, n_in)
for k in ("qpos", "qvel"):
    d[k] = d[k][:T]
for k in ("rewards", "actions"):
    if k in d:
        d[k] = d[k][: T - 1]
np.savez(OUT, **d)
print(f"{IN}: {n_in} frames -> {OUT}: {T} frames "
      f"(episode<=720 leaves RSI starts [0, {max(T - 720, 1)}))")
