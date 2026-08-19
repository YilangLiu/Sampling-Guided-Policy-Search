"""Union BC warm start over multiple skill references (MULTIGAIT_PLAN D5).

Behavior-clones ONE state actor on the pooled noise-augmented corrective
datasets of several references: for each per-skill npz, observations are
computed against ITS reference (a single-ref env per skill; the 53-D
features are body-frame/reference-relative, so the original unshifted
references are used — lane shifts in the training ensemble are invisible
to the policy), targets are that skill's recorded DIAL expert actions.
One normalizer is fit on the union; regression is pooled. State-only:
the vision union route is Phase 3b.

The per-skill dataset construction mirrors sgps/utils/bc_trot_warmstart.py
exactly (1 clean + 8 noise-augmented copies, joint noise 0.02 rad, qvel
noise 0.05, pre-squash targets); that proven single-ref tool is left
untouched.

Usage:
  python sgps/utils/bc_union_warmstart.py <out.warmstart> <ref1.npz> <ref2.npz> [...]
"""
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
from jax import config

config.update("jax_enable_x64", True)

import jax.numpy as jp
import numpy as np
import optax
from brax.io import model
from mujoco import mjx

from sgps.envs import go2_sample_apg as _sgps_env
from sgps.training import fopg_train

OUT_PATH = sys.argv[1]
REF_PATHS = sys.argv[2:]
assert len(REF_PATHS) >= 2, "union BC needs at least two references"

BC_STEPS = 3000
BC_LR = 1e-3
AUG_COPIES = 8
AUG_QPOS = 0.02
AUG_QVEL = 0.05


def make_env(ref_path):
  cfg = _sgps_env.default_config()
  cfg["env"]["terrain"] = "flat"
  cfg["env"]["reset2ref"] = False
  cfg["env"]["reference_state_init"] = True
  cfg["env"]["reference_loop"] = False
  cfg["env"]["reference_path"] = ref_path
  cfg["env"]["impratio"] = 100
  cfg["Kp"], cfg["Kd"], cfg["ctrl_dt"] = 30.0, 0.65, 0.02
  cfg["pert_config"]["enable"] = False
  cfg["env"]["rsi_min_frame"] = 0
  cfg["env"]["rsi_max_frame"] = 1
  return _sgps_env.Go2SampleAPG(config=cfg)


def ref_dataset(ref_path, rng):
  """(obs [N,53], pre-squash targets [N,12]) for one reference."""
  ref = dict(np.load(ref_path))
  n = ref["qpos"].shape[0] - 1
  env = make_env(ref_path)
  loc = np.asarray(env.action_loc)
  scale = np.asarray(env.action_scale)
  assert "actions" in ref, f"{ref_path} lacks recorded expert actions"
  a_pol = np.clip(ref["actions"][:n], -0.999, 0.999)
  mu_tgt = np.arctanh(a_pol)

  state = jax.jit(env.reset)(jax.random.PRNGKey(0))
  info0 = jax.device_get(state.info)
  prev_ctrl = np.concatenate(
      [loc[None], loc[None] + a_pol[:-1] * scale[None]], axis=0
  )

  def obs_at(qp, qv, step_t, last_a):
    d = state.data.replace(qpos=qp, qvel=qv)
    d = mjx.forward(env.mjx_model, d)
    info = dict(info0)
    info["step"] = step_t
    info["ref_idx"] = jp.zeros((), jp.int32)
    info["last_action"] = last_a
    return env._get_obs(d, info)

  batched_obs = jax.jit(jax.vmap(obs_at))
  steps_t = np.arange(n)
  obs_blocks, tgt_blocks = [], []
  for k in range(1 + AUG_COPIES):
    qp = ref["qpos"][:n].copy()
    qv = ref["qvel"][:n].copy()
    if k > 0:  # RSI-tier noise: joints + full qvel, base pose untouched
      qp[:, 7:19] += AUG_QPOS * rng.standard_normal((n, 12))
      qv += AUG_QVEL * rng.standard_normal(qv.shape)
    obs_blocks.append(
        np.asarray(
            batched_obs(
                jp.asarray(qp),
                jp.asarray(qv),
                jp.asarray(steps_t, dtype=env._dtype),
                jp.asarray(prev_ctrl, dtype=env._dtype),
            )
        )
    )
    tgt_blocks.append(mu_tgt)
  obs = np.concatenate(obs_blocks, axis=0)
  tgt = np.concatenate(tgt_blocks, axis=0)
  print(f"{ref_path}: obs {obs.shape} (1 clean + {AUG_COPIES} noised)")
  return env, obs, tgt


def main():
  rng = np.random.default_rng(0)
  envs, obs_all, tgt_all = [], [], []
  for p in REF_PATHS:
    env, obs, tgt = ref_dataset(p, rng)
    envs.append(env)
    obs_all.append(obs)
    tgt_all.append(tgt)
  obs = np.concatenate(obs_all, axis=0)
  mu_tgt = np.concatenate(tgt_all, axis=0)
  print(f"union dataset: obs {obs.shape}, targets {mu_tgt.shape}")

  norm = fopg_train.RunningMeanStd(
      mean=jp.asarray(obs.mean(0), dtype=jp.float32),
      var=jp.asarray(obs.var(0) + 1e-4, dtype=jp.float32),
      count=jp.asarray(float(obs.shape[0]), dtype=jp.float32),
  )
  obs_n = np.asarray(
      fopg_train.rms_normalize(norm, jp.asarray(obs))
  ).astype(np.float32)

  env0 = envs[0]
  # SGPS_ACTOR_HIDDEN=256,128,64 widens the actor (must match the
  # downstream trainer's actor_hidden override).
  hid = tuple(
      int(x)
      for x in os.environ.get("SGPS_ACTOR_HIDDEN", "128,64,32").split(",")
  )
  actor = fopg_train.ActorMLP(action_size=env0.action_size, hidden=hid)
  print(f"actor hidden: {hid}")
  params = actor.init(
      jax.random.PRNGKey(1), jp.zeros((obs.shape[1],), jp.float32)
  )

  obs_j = jp.asarray(obs_n)
  tgt_j = jp.asarray(mu_tgt, dtype=jp.float32)
  BATCH = 4096  # pooled set is ~4x the single-ref one; minibatch it

  def loss_fn(p, sel):
    mu, _ = actor.apply(p, obs_j[sel])
    return jp.mean((mu - tgt_j[sel]) ** 2)

  opt = optax.adam(BC_LR)
  opt_state = opt.init(params)

  @jax.jit
  def train_step(p, s, key):
    sel = jax.random.randint(key, (BATCH,), 0, obs_j.shape[0])
    loss, grads = jax.value_and_grad(loss_fn)(p, sel)
    updates, s = opt.update(grads, s)
    return optax.apply_updates(p, updates), s, loss

  key = jax.random.PRNGKey(2)
  for i in range(BC_STEPS):
    key, k = jax.random.split(key)
    params, opt_state, loss = train_step(params, opt_state, k)
    if i % 500 == 0 or i == BC_STEPS - 1:
      print(f"  bc step {i}: mse {float(loss):.5f}")

  model.save_params(OUT_PATH, (norm, jax.device_get(params)))
  print(f"Saved UNION BC warm start to {OUT_PATH}")

  # Closed-loop sanity per skill: deterministic rollout from frame 0 on
  # each reference's own env; report survival frames and forward speed.
  policy = jax.jit(
      fopg_train.make_policy_factory(actor, "state", True)(
          (norm, params), deterministic=True
      )
  )
  for p, env in zip(REF_PATHS, envs):
    step = jax.jit(env.step)
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    q0 = np.asarray(s.data.qpos)
    t = 0
    for t in range(1, 301):
      a, _ = policy(s.obs, jax.random.PRNGKey(0))
      s = step(s, a)
      if bool(s.done):
        break
    q1 = np.asarray(s.data.qpos)
    vx = (q1[0] - q0[0]) / (t * 0.02)
    print(f"  sanity {p}: {t} frames, vx {vx:.2f} m/s"
          f" {'(died)' if bool(s.done) else ''}")


if __name__ == "__main__":
  main()
