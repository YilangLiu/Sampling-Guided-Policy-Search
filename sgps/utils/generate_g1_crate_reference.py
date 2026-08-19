"""Generate a G1 push-crate reference with the online DIAL sampler on
the crate scene, validate (robot gates + crate displacement), and save.

Defaults reproduce the adopted-generation config (a 10 s quasi-static
creep-push on the stock crate; the adopted reference is its longest
pose-clean prefix, cut with sgps/utils/truncate_reference.py — see
results/ADOPTED.md). Run from the repo root:

  JAX_ENABLE_X64=1 python sgps/utils/generate_g1_crate_reference.py \
      [num_steps] [out.npz] [gait] [vx] [duty,cadence_hz,amplitude_m] \
      [upright] [n_samples] [seed] [ramp_s] [crate_mass] \
      [crate_friction] [contact_w] [hsample] [vel_w] [crate_vel_w] \
      [ang_vel_w]

Zero/empty positionals keep the g1_crate_ref.default_gen_config()
values; crate_mass/crate_friction 0 keep the scene XML's crate.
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

from sgps.envs import g1_crate_ref, g1_sample_apg

NUM_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else "references/g1_push_crate_gen.npz"
GAIT = sys.argv[3] if len(sys.argv) > 3 else ""
VX = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
GAIT_PARAMS = (
    [float(v) for v in sys.argv[5].split(",")]
    if len(sys.argv) > 5 and sys.argv[5] not in ("-", "")
    else []
)
UPRIGHT = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
N_SAMPLES = int(sys.argv[7]) if len(sys.argv) > 7 else 0
SEED = int(sys.argv[8]) if len(sys.argv) > 8 else 0
RAMP = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
CRATE_MASS = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
CRATE_FRICTION = float(sys.argv[11]) if len(sys.argv) > 11 else 0.0
CONTACT_W = float(sys.argv[12]) if len(sys.argv) > 12 else 0.0
HSAMPLE = int(sys.argv[13]) if len(sys.argv) > 13 else 0
VEL_W = float(sys.argv[14]) if len(sys.argv) > 14 else 0.0
CRATE_VEL_W = float(sys.argv[15]) if len(sys.argv) > 15 else 0.0
ANGVEL_W = float(sys.argv[16]) if len(sys.argv) > 16 else 0.0


def main():
  cfg = g1_sample_apg.default_config()
  cfg.env.terrain = "crate"
  # Contact-start: arms anchor at the push pose (the scene keyframe).
  cfg.env.action_loc_override = list(g1_crate_ref.G1_PUSH_ACTION_LOC)
  cfg.ctrl_dt = 0.02
  cfg.pert_config.enable = False
  env = g1_sample_apg.G1SampleAPG(config=cfg)
  if CRATE_MASS > 0 or CRATE_FRICTION > 0:
    from mujoco import mjx as _mjx
    mm = env._mj_model
    if CRATE_MASS > 0:
      mm.body_mass[mm.body("crate_body").id] = CRATE_MASS
    if CRATE_FRICTION > 0:
      mm.dof_frictionloss[mm.joint("crate_slide").dofadr[0]] = CRATE_FRICTION
    env._mjx_model = _mjx.put_model(mm, impl=env._config.impl)
    print(f"crate override: mass={CRATE_MASS or 'xml'} "
          f"friction={CRATE_FRICTION or 'xml'}")

  gcfg = g1_crate_ref.default_gen_config()
  if NUM_STEPS > 0:
    gcfg.num_steps = NUM_STEPS
  if GAIT:
    gcfg.gait = GAIT
  if VX > 0:
    gcfg.default_vx = VX
  if GAIT_PARAMS:
    gcfg.gait_params = list(GAIT_PARAMS)
  if UPRIGHT > 0:
    gcfg.reward_scales.upright = UPRIGHT
  if N_SAMPLES > 0:
    gcfg.num_samples = N_SAMPLES
  if RAMP > 0:
    gcfg.ramp_up_time = RAMP
  if CONTACT_W > 0:
    gcfg.reward_scales.crate_contact = CONTACT_W
  if HSAMPLE > 0:
    gcfg.hsample = HSAMPLE
  if VEL_W > 0:
    gcfg.reward_scales.vel = VEL_W
  if CRATE_VEL_W > 0:
    gcfg.reward_scales.crate_vel = CRATE_VEL_W
  if ANGVEL_W > 0:
    gcfg.reward_scales.ang_vel = ANGVEL_W
  gen = g1_crate_ref.G1PushCrateGenerator(env, gcfg)
  print(
      f"Generating: N={gen.num_samples}, Hsample={gen.hsample}, "
      f"steps={gcfg.num_steps}, vx={gcfg.default_vx}, gait={gcfg.gait}, "
      f"gait_params={list(gcfg.gait_params)}, "
      f"upright={gcfg.reward_scales.upright}, seed={SEED}"
  )
  t0 = time.time()
  qpos, qvel, rews, acts = gen.generate(jax.random.PRNGKey(SEED))
  print(
      f"Generated {qpos.shape[0]} frames in {time.time() - t0:.0f} s "
      f"(mean task reward {rews.mean():.3f}, crate dx "
      f"{qpos[-1, -1] - qpos[0, -1]:+.2f} m)"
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
  stats = g1_crate_ref.validate_reference(qpos, qvel, float(env.dt))
  print(f"Validation passed: {stats}")


if __name__ == "__main__":
  main()
