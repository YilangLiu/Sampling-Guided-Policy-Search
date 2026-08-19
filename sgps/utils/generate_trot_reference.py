"""Generate a trot reference with the online DIAL sampler on the damped
training plant (Kp=30, Kd=0.65), validate, and save — including the
executed expert actions (the BC warm-start targets).

This is how references/go2_trot_online_1000f.npz was made; the runner's
SGPS_GENERATE_ONLY path is equivalent but uses default_gen_config()'s
num_steps (480 -> 481 frames) and skips the actions-dependent BC pipeline
only if you never warm start.

Run from the repo root:
  JAX_ENABLE_X64=1 python sgps/utils/generate_trot_reference.py \
      [num_steps] [out.npz]
Defaults: 999 steps -> 1000 frames = 20.0 s at dt=0.02,
references/go2_trot_online_1000f.npz.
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

from sgps.envs import go2_online_ref, go2_sample_apg

NUM_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 999
OUT = sys.argv[2] if len(sys.argv) > 2 else "references/go2_trot_online_1000f.npz"


def main():
  cfg = go2_sample_apg.default_config()
  cfg.Kp, cfg.Kd, cfg.ctrl_dt = 30.0, 0.65, 0.02
  cfg.env.impratio = 100
  cfg.pert_config.enable = False
  env = go2_sample_apg.Go2SampleAPG(config=cfg)

  gcfg = go2_online_ref.default_gen_config()
  gcfg.num_steps = NUM_STEPS
  gen = go2_online_ref.OnlineReferenceGenerator(env, gcfg)
  print(
      f"Generating: N={gen.num_samples}, Hsample={gen.hsample}, "
      f"steps={gcfg.num_steps}, vx={gcfg.default_vx}, gait={gcfg.gait}"
  )
  t0 = time.time()
  qpos, qvel, rews, acts = gen.generate(jax.random.PRNGKey(0))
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
  stats = go2_online_ref.validate_reference(qpos, qvel, float(env.dt))
  print(f"Validation passed: {stats}")


if __name__ == "__main__":
  main()
