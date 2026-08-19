"""Generate a G1 humanoid gait reference with the online DIAL sampler on
the playground-vendored position-servo plant, validate, and save —
including the executed expert actions (the BC warm-start targets). The
G1 counterpart of generate_h1_reference.py (same arg surface).

Run from the repo root:
  JAX_ENABLE_X64=1 python sgps/utils/generate_g1_reference.py \
      [num_steps] [out.npz] [gait] [vx] [duty,cadence_hz,amplitude_m] \
      [preset dial|stiff|stiff-up] [scale_factor] [n_samples] [upright] [seed]
Defaults: 999 steps -> 1000 frames, references/g1_trot_online_1000f.npz,
gait jog at the G1-rescaled timing [0.3, 1.7, 0.10] (g1_online_ref
default), vx 0.8, the H1-validated stiff-up reward recipe, N=4096.
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")

import time

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "high")

import numpy as np

from sgps.envs import g1_online_ref, g1_sample_apg

NUM_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 999
OUT = sys.argv[2] if len(sys.argv) > 2 else "references/g1_trot_online_1000f.npz"
GAIT = sys.argv[3] if len(sys.argv) > 3 else "jog"
VX = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
GAIT_PARAMS = (
    [float(v) for v in sys.argv[5].split(",")]
    if len(sys.argv) > 5 and sys.argv[5] not in ("-", "")
    else []
)
PRESET = sys.argv[6] if len(sys.argv) > 6 else "stiff-up"
SCALE_FACTOR = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
N_SAMPLES = int(sys.argv[8]) if len(sys.argv) > 8 else 4096
UPRIGHT = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
SEED = int(sys.argv[10]) if len(sys.argv) > 10 else 0


def main():
  cfg = g1_sample_apg.default_config()
  cfg.ctrl_dt = 0.02
  cfg.pert_config.enable = False
  if SCALE_FACTOR != 1.0:
    cfg.env.action_scale = [
        SCALE_FACTOR * s for s in g1_sample_apg.G1_ACTION_SCALE
    ]
  env = g1_sample_apg.G1SampleAPG(config=cfg)

  gcfg = g1_online_ref.default_gen_config()
  gcfg.num_steps = NUM_STEPS
  gcfg.gait = GAIT
  gcfg.default_vx = VX
  if GAIT_PARAMS:
    gcfg.gait_params = list(GAIT_PARAMS)
  # The g1 default config already carries the H1-validated stiff-up
  # recipe (gaits 0.1, yaw 0.3, height 1.0 @ pelvis, upright 1.5);
  # "dial" downgrades to the dial-mpc weights, "stiff" to upright 0.5.
  if PRESET == "dial":
    gcfg.reward_scales.gaits = 0.0125
    gcfg.reward_scales.upright = 0.5
    gcfg.reward_scales.yaw = 0.1
    gcfg.reward_scales.height = 0.5
  elif PRESET == "stiff":
    gcfg.reward_scales.upright = 0.5
  elif PRESET != "stiff-up":
    raise ValueError(
        f"unknown reward preset {PRESET!r} (dial | stiff | stiff-up)"
    )
  if N_SAMPLES > 0:
    gcfg.num_samples = N_SAMPLES
  if UPRIGHT > 0:
    gcfg.reward_scales.upright = UPRIGHT
  gen = g1_online_ref.G1OnlineReferenceGenerator(env, gcfg)
  print(
      f"Generating: N={gen.num_samples}, Hsample={gen.hsample}, "
      f"steps={gcfg.num_steps}, vx={gcfg.default_vx}, gait={gcfg.gait}, "
      f"gait_params={list(gcfg.gait_params) or 'table'}, preset={PRESET}, "
      f"scale={SCALE_FACTOR}, upright={UPRIGHT or 'preset'}, seed={SEED}"
  )
  t0 = time.time()
  qpos, qvel, rews, acts = gen.generate(jax.random.PRNGKey(SEED))
  print(
      f"Generated {qpos.shape[0]} frames in {time.time() - t0:.0f} s "
      f"(mean task reward {rews.mean():.3f}, actions {acts.shape})"
  )

  np.savez(
      OUT,
      qpos=np.asarray(qpos),
      qvel=np.asarray(qvel),
      rewards=np.asarray(rews),
      actions=np.asarray(acts),
      dt=np.array(float(env.dt)),
  )
  print(f"Saved to {OUT}")
  stats = g1_online_ref.validate_reference(qpos, qvel, float(env.dt))
  print(f"Validation passed: {stats}")


if __name__ == "__main__":
  main()
