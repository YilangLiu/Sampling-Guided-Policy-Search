"""Graft a trained state-mode ActorMLP into a VisionActor warm start.

The VisionActor's mu-net input is concat(encoder_out[128], proprio[53]).
Copy the trained MLP into the proprio rows of the first mu-net Dense and
zero the encoder rows: the grafted policy's output is then EXACTLY the
trained state policy's output (depth-independent) at step 0, and the
encoder comes online through training gradients (its first-layer rows get
nonzero gradient immediately, and the encoder itself follows once those
rows move off zero).

This is the strongest vision init when a trained state policy exists
(references/go2_trot_online_vision.warmstart was made this way from the
state-r2-bc checkpoint). The state-free alternative is
bc_trot_warmstart.py --vision.

Usage: python sgps/utils/graft_vision_warmstart.py <state_ckpt> <out.warmstart>
"""
import sys

import jax
from jax import config

config.update("jax_enable_x64", True)

import jax.numpy as jp
import numpy as np
from brax.io import model

from sgps.training import fopg_train

STATE_CKPT, OUT = sys.argv[1], sys.argv[2]
OBS, ACT, ENC = 53, 12, 128
CAM_RES, FRAME_STACK = (64, 64), 3


def main():
  norm, mlp = model.load_params(STATE_CKPT)[:2]
  mlp_p = mlp["params"]
  print("ActorMLP layers:", sorted(mlp_p.keys()))

  vision = fopg_train.VisionActor(
      action_size=ACT, encoder_dim=ENC, hidden=(128, 64, 32), logstd_init=-2.0
  )
  vp = vision.init(
      jax.random.PRNGKey(0),
      jp.zeros((CAM_RES[1], CAM_RES[0], FRAME_STACK), jp.float32),
      jp.zeros((OBS,), jp.float32),
  )
  vp = jax.tree.map(np.asarray, vp)
  print("VisionActor layers:", sorted(vp["params"].keys()))

  # VisionActor Dense_0 is the encoder trunk projection; the mu-net starts
  # at Dense_1 (kernel (ENC+OBS, 128)). ActorMLP's mu-net starts at Dense_0.
  p = vp["params"]
  d1 = p["Dense_1"]["kernel"]
  assert d1.shape == (ENC + OBS, 128), d1.shape
  src0 = np.asarray(mlp_p["Dense_0"]["kernel"])
  assert src0.shape == (OBS, 128), src0.shape
  new_d1 = np.zeros_like(d1)
  new_d1[ENC:] = src0
  p["Dense_1"]["kernel"] = new_d1
  p["Dense_1"]["bias"] = np.asarray(mlp_p["Dense_0"]["bias"])
  for v_name, s_name in [
      ("LayerNorm_1", "LayerNorm_0"),
      ("Dense_2", "Dense_1"),
      ("LayerNorm_2", "LayerNorm_1"),
      ("Dense_3", "Dense_2"),
      ("LayerNorm_3", "LayerNorm_2"),
      ("Dense_4", "Dense_3"),
  ]:
    src = jax.tree.map(np.asarray, mlp_p[s_name])
    dst = p[v_name]
    for k in dst:
      assert dst[k].shape == src[k].shape, (
          v_name,
          k,
          dst[k].shape,
          src[k].shape,
      )
    p[v_name] = src
  p["logstd"] = np.asarray(mlp_p["logstd"])

  # Equivalence check: the grafted VisionActor must reproduce the state
  # actor's mu for arbitrary depth input.
  actor_mlp = fopg_train.ActorMLP(action_size=ACT)
  rng = np.random.default_rng(0)
  for _ in range(3):
    proprio = jp.asarray(rng.standard_normal(OBS), jp.float32)
    depth = jp.asarray(
        rng.uniform(0, 1, (CAM_RES[1], CAM_RES[0], FRAME_STACK)), jp.float32
    )
    mu_v, _ = vision.apply(vp, depth, proprio)
    mu_s, _ = actor_mlp.apply(mlp, proprio)
    err = float(jp.abs(mu_v - mu_s).max())
    assert err < 1e-5, err
  print("equivalence check passed: grafted VisionActor == state ActorMLP")

  model.save_params(OUT, (norm, vp))
  print(f"Saved vision warm start to {OUT}")


if __name__ == "__main__":
  main()
