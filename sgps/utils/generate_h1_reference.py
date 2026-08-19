"""Generate a humanoid gait reference with the online DIAL sampler on the
H1 position-PD training plant, validate, and save — including the executed
expert actions (the BC warm-start targets). The H1 counterpart of
generate_trot_reference.py.

Run from the repo root:
  JAX_ENABLE_X64=1 python sgps/utils/generate_h1_reference.py \
      [num_steps] [out.npz] [gait] [vx] [duty,cadence_hz,amplitude_m]
Defaults: 999 steps -> 1000 frames = 20.0 s at dt=0.02,
references/h1_trot_online_1000f.npz, gait jog (dial-mpc's 2 Hz
flight-phase gait — this project's "humanoid trot"), vx 1.0, the gait
table's params. The optional 5th arg overrides duty/cadence/amplitude
(the stride-frequency retune lever: the jog table is speed-matched to
the torque plant's 2.0 m/s — at 1.0 m/s its 2 Hz cadence implies 0.25 m
strides and the sampler runs away to the gait's natural speed instead).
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

from sgps.envs import h1_online_ref, h1_sample_apg

NUM_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 999
OUT = sys.argv[2] if len(sys.argv) > 2 else "references/h1_trot_online_1000f.npz"
GAIT = sys.argv[3] if len(sys.argv) > 3 else "jog"
VX = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
GAIT_PARAMS = (
    [float(v) for v in sys.argv[5].split(",")]
    if len(sys.argv) > 5 and sys.argv[5] not in ("-", "")
    else []
)
# Reward preset: "dial" = the dial-mpc H1 weights (h1_online_ref
# defaults); "stiff" = the run-1 posture-stiff set (gaits 0.1 normalized,
# height 1.0 at the reachable pelvis 0.98, yaw 0.3) that held the robot
# up for a full 20 s where the dial weights let it pitch over by t=3 s
# on this stiffer position-servo plant.
PRESET = sys.argv[6] if len(sys.argv) > 6 else "dial"
# Action-envelope shrink factor around the dial midpoint anchors (1.0 =
# dial's sampling half-spans; smaller = implicit posture regularization —
# NOTE 0.6x removed the recovery authority and fell where 1.0 stood).
SCALE_FACTOR = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
N_SAMPLES = int(sys.argv[8]) if len(sys.argv) > 8 else 0  # 0 = default
# Upright-weight override (0 = preset value). A3 showed upright 1.5
# FLIPS the jog (running requires lean); probe gently around 0.5-0.8.
UPRIGHT = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
SEED = int(sys.argv[10]) if len(sys.argv) > 10 else 0


def main():
  cfg = h1_sample_apg.default_config()
  cfg.ctrl_dt = 0.02
  cfg.pert_config.enable = False
  if SCALE_FACTOR != 1.0:
    cfg.env.action_scale = [
        SCALE_FACTOR * s for s in h1_sample_apg.H1_ACTION_SCALE
    ]
  env = h1_sample_apg.H1SampleAPG(config=cfg)

  gcfg = h1_online_ref.default_gen_config()
  gcfg.num_steps = NUM_STEPS
  gcfg.gait = GAIT
  gcfg.default_vx = VX
  gcfg.gait_params = list(GAIT_PARAMS)
  if PRESET in ("stiff", "stiff-up"):
    gcfg.reward_scales.gaits = 0.1
    gcfg.reward_scales.yaw = 0.3
    gcfg.reward_scales.height = 1.0
    gcfg.base_height = 0.98
    if PRESET == "stiff-up":
      # Arm A jogged 20 s at command speed with a textbook footfall but a
      # sustained ~0.4 rad forward lean: buy the torso back upright.
      gcfg.reward_scales.upright = 1.5
  elif PRESET != "dial":
    raise ValueError(
        f"unknown reward preset {PRESET!r} (dial | stiff | stiff-up)"
    )
  if N_SAMPLES > 0:
    gcfg.num_samples = N_SAMPLES
  if UPRIGHT > 0:
    gcfg.reward_scales.upright = UPRIGHT
  gen = h1_online_ref.H1OnlineReferenceGenerator(env, gcfg)
  print(
      f"Generating: N={gen.num_samples}, Hsample={gen.hsample}, "
      f"steps={gcfg.num_steps}, vx={gcfg.default_vx}, gait={gcfg.gait}, "
      f"gait_params={GAIT_PARAMS or 'table'}, preset={PRESET}, "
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
  stats = h1_online_ref.validate_reference(qpos, qvel, float(env.dt))
  print(f"Validation passed: {stats}")


if __name__ == "__main__":
  main()
