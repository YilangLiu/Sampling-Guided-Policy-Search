"""Behavior-clone the online-generated trot reference into a fopg actor
warm start — state mode (ActorMLP) or, with --vision, a VisionActor
(egocentric depth + proprio) so the vision pipeline needs NO state stage.

In vision mode the depth stacks are rendered once per clean reference frame
with the MJX-Warp renderer (frame stack built along the trajectory) and
shared across the noise-augmented copies: the augmentation perturbs joints
and velocities only, which barely moves pixels at 64x64 — its job is to
teach proprio feedback, not vision variation.

There is no recorded action channel to clone directly (the online
generator saves qpos/qvel only), so targets are the PD-consistent actions
that command the next reference pose: a_t = (ref_qpos[t+1, joints] -
action_loc) / action_scale. That is also the plant-correct choice — recorded
sampler ctrls lead the motion on the coarse recording plant.

Purpose: gradient training from scratch reliably converges to a pace-like
lateral gait (base tracking dominates the reward and is gait-agnostic;
flipping a limb phase 180 degrees costs a reward barrier gradient descent
will not cross). Starting inside the trot basin removes the barrier.

Output: (RunningMeanStd, actor_params) usable via SGPS_FOPG_RESTORE.

Run from the repo root:
  JAX_ENABLE_X64=1 python sgps/utils/bc_trot_warmstart.py \
      [reference.npz] [out.warmstart]
"""

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")

import jax
from jax import config

config.update("jax_enable_x64", True)

import jax.numpy as jp
import numpy as np
import optax
from brax.io import model
from mujoco import mjx

from sgps.envs import g1_sample_apg, go2_sample_apg, h1_sample_apg
from sgps.training import fopg_train

VISION = "--vision" in sys.argv
# --no-dropout: disable modality dropout in the vision regression (ablation
# only — the resulting warm start keys actions off depth frame identity and
# downstream fopg stalls; see the loss_fn comment).
NO_DROPOUT = "--no-dropout" in sys.argv
_argv = [a for a in sys.argv[1:] if a not in ("--vision", "--no-dropout")]
# Optional --terrain=<flat|rough|hurdle>: match the task's env.terrain so
# the closed-loop sanity rollout meets the same obstacles as training.
TERRAIN = "flat"
# Optional --robot=<go2|h1>: which plant/env the reference belongs to.
ROBOT = "go2"
for _a in list(_argv):
  if _a.startswith("--terrain="):
    TERRAIN = _a.split("=", 1)[1]
    _argv.remove(_a)
  elif _a.startswith("--robot="):
    ROBOT = _a.split("=", 1)[1]
    _argv.remove(_a)
_DEFAULT_REF = {
    "go2": "references/go2_trot_online_1000f.npz",
    "h1": "references/h1_trot_online_1000f.npz",
    "g1": "references/g1_trot_online_1000f.npz",
}[ROBOT]
_DEFAULT_OUT = {
    "go2": "references/go2_trot_online_bc{}.warmstart",
    "h1": "references/h1_trot_online_bc{}.warmstart",
    "g1": "references/g1_trot_online_bc{}.warmstart",
}[ROBOT].format("_vision" if VISION else "")
REF_PATH = _argv[0] if len(_argv) > 0 else _DEFAULT_REF
OUT_PATH = _argv[1] if len(_argv) > 1 else _DEFAULT_OUT
BC_STEPS = 3000
BC_LR = 1e-3
# Vision-mode settings (mirror fopg_config defaults).
CAM_RES = (64, 64)  # (width, height), render-context convention
FRAME_STACK = 3
DEPTH_SCALE = 3.0
VISION_BATCH = 1024  # minibatched regression (conv actor, unlike the MLP)
# Noise-augmented copies per frame (RSI-tier joint/velocity noise, same
# corrective target): pure on-reference BC has no feedback — closed-loop it
# drifts off the tube within a stride and stalls. Teaching "from a nearby
# state, command the reference pose" is what makes the warm start hold up
# under early exploration noise.
AUG_COPIES = 8
AUG_QPOS = 0.02
AUG_QVEL = 0.05


def main():
  ref = dict(np.load(REF_PATH))
  n = ref["qpos"].shape[0] - 1  # obs at t, target pose from t+1

  _sgps_env = {
      "go2": go2_sample_apg, "h1": h1_sample_apg, "g1": g1_sample_apg,
  }[ROBOT]
  _EnvClass = getattr(
      _sgps_env,
      {"go2": "Go2SampleAPG", "h1": "H1SampleAPG", "g1": "G1SampleAPG"}[
          ROBOT
      ],
  )
  cfg = _sgps_env.default_config()
  cfg["env"]["terrain"] = TERRAIN
  if TERRAIN == "crate" and ROBOT == "g1":
    # Crate references are generated with the push-pose action anchor
    # (default scale); the recorded actions only decode correctly
    # under the same anchor.
    from sgps.envs import g1_crate_ref
    cfg["env"]["action_loc_override"] = list(g1_crate_ref.G1_PUSH_ACTION_LOC)
  cfg["env"]["reset2ref"] = False
  cfg["env"]["reference_state_init"] = True
  cfg["env"]["reference_loop"] = False
  cfg["env"]["reference_path"] = REF_PATH
  cfg["env"]["impratio"] = 100
  if ROBOT == "go2":
    # The Go2 trot-plant gains. H1 keeps its default per-joint dial-mpc
    # gains (type-locked lists — a scalar assignment would raise anyway).
    cfg["Kp"] = 30.0
    cfg["Kd"] = 0.65
  cfg["ctrl_dt"] = 0.02
  cfg["pert_config"]["enable"] = False
  # Pin resets to frame 0 so the closed-loop sanity rollout is reproducible.
  cfg["env"]["rsi_min_frame"] = 0
  cfg["env"]["rsi_max_frame"] = 1
  env = _EnvClass(config=cfg)

  loc = np.asarray(env.action_loc)
  scale = np.asarray(env.action_scale)

  if "actions" in ref:
    # True expert controls recorded by the online generator, already in the
    # policy's units (acts[t] maps qpos[t] -> qpos[t+1]). Strictly better
    # than PD-consistent pose targets, which lag the motion at Kp=30.
    a_pol = np.clip(ref["actions"][:n], -0.999, 0.999)
    print("targets: recorded expert actions")
  else:
    # PD-consistent fallback: command the next reference joint pose.
    a_pol = np.clip((ref["qpos"][1:, 7:] - loc) / scale, -0.999, 0.999)
    print("targets: PD-consistent next-pose (no actions in npz)")
  mu_tgt = np.arctanh(a_pol)  # pre-tanh regression targets
  print(f"targets: {mu_tgt.shape}")

  # Observations at reference states t = 0..n-1, batched (one vmapped FK +
  # obs evaluation instead of a serial python loop).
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
  rng = np.random.default_rng(0)
  obs_blocks, tgt_blocks = [], []
  for k in range(1 + AUG_COPIES):
    qp = ref["qpos"][:n].copy()
    qv = ref["qvel"][:n].copy()
    if k > 0:  # RSI-tier noise: joints + full qvel, base pose untouched
      qp[:, 7:] += AUG_QPOS * rng.standard_normal((n, qp.shape[1] - 7))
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
  mu_tgt = np.concatenate(tgt_blocks, axis=0)
  print(f"BC dataset: obs {obs.shape}, targets {mu_tgt.shape} "
        f"(1 clean + {AUG_COPIES} noised copies)")

  norm = fopg_train.RunningMeanStd(
      mean=jp.asarray(obs.mean(0), dtype=jp.float32),
      var=jp.asarray(obs.var(0) + 1e-4, dtype=jp.float32),
      count=jp.asarray(float(n * 100), dtype=jp.float32),
  )
  obs_n = np.asarray(fopg_train.rms_normalize(norm, jp.asarray(obs))).astype(
      np.float32
  )

  if VISION:
    _bc_vision(env, ref, n, obs_n, mu_tgt, norm)
    return

  actor = fopg_train.ActorMLP(action_size=env.action_size)
  params = actor.init(jax.random.PRNGKey(1), jp.zeros((obs.shape[1],), jp.float32))

  def loss_fn(p):
    mu, _ = actor.apply(p, jp.asarray(obs_n))
    return jp.mean((mu - jp.asarray(mu_tgt, dtype=jp.float32)) ** 2)

  opt = optax.adam(BC_LR)
  opt_state = opt.init(params)

  @jax.jit
  def train_step(p, s):
    loss, grads = jax.value_and_grad(loss_fn)(p)
    updates, s = opt.update(grads, s)
    return optax.apply_updates(p, updates), s, loss

  for i in range(BC_STEPS):
    params, opt_state, loss = train_step(params, opt_state)
    if i % 500 == 0 or i == BC_STEPS - 1:
      print(f"  bc step {i}: mse {float(loss):.5f}")

  model.save_params(OUT_PATH, (norm, jax.device_get(params)))
  print(f"Saved BC warm start to {OUT_PATH}")

  # Closed-loop sanity: gait pattern of the raw BC policy from frame 0.
  policy = jax.jit(
      fopg_train.make_policy_factory(actor, "state", True)(
          (norm, params), deterministic=True
      )
  )
  step = jax.jit(env.step)
  s = jax.jit(env.reset)(jax.random.PRNGKey(0))
  s.info["step"] = jp.zeros_like(s.info["step"])
  s.info["init_step"] = jp.zeros_like(s.info["init_step"])
  d0 = s.data.replace(
      qpos=env.kinematic_ref_qpos[0], qvel=env.kinematic_ref_qvel[0]
  )
  s = s.replace(data=mjx.forward(env.mjx_model, d0))
  _site_names = {
      "go2": ("FL_foot", "FR_foot", "RL_foot", "RR_foot"),
      "h1": ("left_foot", "right_foot"),
      "g1": ("left_foot", "right_foot"),
  }[ROBOT]
  site_ids = jp.array(
      [env._mj_model.site(nm).id for nm in _site_names]
  )
  qs, fz = [], []
  horizon = min(720, n)
  for t in range(horizon):
    a, _ = policy(s.obs, jax.random.PRNGKey(0))
    s = step(s, a)
    qs.append(np.asarray(s.data.qpos))
    fz.append(np.asarray(s.data.site_xpos)[np.asarray(site_ids), 2])
    if bool(s.done):
      break
  qs, fz = np.stack(qs), np.stack(fz)
  stance = (fz < {"go2": 0.03, "h1": 0.03, "g1": 0.05}[ROBOT])[20:].astype(float)

  def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")

  if ROBOT == "go2":
    print(
        f"BC closed-loop: survived {len(qs)}/{horizon}, "
        f"dx {qs[-1, 0] - qs[0, 0]:+.2f} m, z_med {np.median(qs[:, 2]):.3f}, "
        f"FL-RR {corr(stance[:, 0], stance[:, 3]):+.2f}, "
        f"FR-RL {corr(stance[:, 1], stance[:, 2]):+.2f}, "
        f"FL-FR {corr(stance[:, 0], stance[:, 1]):+.2f} (trot: +, +, -)"
    )
  else:
    print(
        f"BC closed-loop: survived {len(qs)}/{horizon}, "
        f"dx {qs[-1, 0] - qs[0, 0]:+.2f} m, z_med {np.median(qs[:, 2]):.3f}, "
        f"L-R {corr(stance[:, 0], stance[:, 1]):+.2f} (alternating: -)"
    )


def _bc_vision(env, ref, n, obs_n, mu_tgt, norm):
  """BC a VisionActor directly on (rendered depth, proprio) -> expert action.

  The vision pipeline's basin-setting stage: no state actor, no graft.
  """
  # Depth stacks along the CLEAN reference trajectory, shared across the
  # noise-augmented copies (joint/velocity noise barely moves 64x64 pixels;
  # the augmentation's job is proprio feedback).
  assets = fopg_train.VisionAssets(env.mj_model, 1, "egocentric", CAM_RES)
  render = jax.jit(fopg_train.make_depth_render_fn(assets, DEPTH_SCALE))
  wd = assets.warp_data
  frames = []
  for t in range(n):
    wd, fr = render(
        wd, jp.asarray(ref["qpos"][t][None]), jp.asarray(ref["qvel"][t][None])
    )
    frames.append(np.asarray(fr[0]))
  frames = np.stack(frames).astype(np.float32)  # (n, h, w)
  # Stack channel order matches _update_frame_stack: oldest -> newest, so
  # channel c at frame t holds frame max(0, t - (FRAME_STACK - 1 - c)).
  stacks = np.zeros(frames.shape + (FRAME_STACK,), np.float32)
  for c in range(FRAME_STACK):
    for t in range(n):
      stacks[t, ..., c] = frames[max(0, t - (FRAME_STACK - 1 - c))]
  print(f"rendered {n} reference depth frames -> stacks {stacks.shape}")

  # Pairs index into the unique per-frame stacks (aug copies share depth).
  frame_idx = np.tile(np.arange(n), obs_n.shape[0] // n)

  actor = fopg_train.VisionActor(action_size=env.action_size)
  params = actor.init(
      jax.random.PRNGKey(1),
      jp.zeros((CAM_RES[1], CAM_RES[0], FRAME_STACK), jp.float32),
      jp.zeros((obs_n.shape[1],), jp.float32),
  )

  stacks_j = jp.asarray(stacks)
  obs_j = jp.asarray(obs_n)
  tgt_j = jp.asarray(mu_tgt, dtype=jp.float32)
  idx_j = jp.asarray(frame_idx)

  def loss_fn(p, sel, drop):
    # Modality dropout: zero the depth stack on half the samples. Without
    # it the regression satisfies every noise-augmented copy of frame t by
    # keying the action off the (shared, clean) depth image — a visual
    # frame-identity lookup with NO proprio feedback pathway, which trots
    # open-loop for a stride then falls and gives RL nothing to amplify
    # (observed: the r5 run plateaued at ~16% of ceiling). Dropping depth
    # forces the proprio pathway to carry the corrective mapping on its
    # own, exactly like the state BC.
    depth = jp.where(drop[:, None, None, None], 0.0, stacks_j[idx_j[sel]])
    mu = jax.vmap(lambda d, o: actor.apply(p, d, o)[0])(depth, obs_j[sel])
    return jp.mean((mu - tgt_j[sel]) ** 2)

  opt = optax.adam(BC_LR)
  opt_state = opt.init(params)

  @jax.jit
  def train_step(p, s, key):
    sel_key, drop_key = jax.random.split(key)
    sel = jax.random.randint(sel_key, (VISION_BATCH,), 0, obs_j.shape[0])
    drop = jax.random.bernoulli(
        drop_key, 0.0 if NO_DROPOUT else 0.5, (VISION_BATCH,))
    loss, grads = jax.value_and_grad(loss_fn)(p, sel, drop)
    updates, s = opt.update(grads, s)
    return optax.apply_updates(p, updates), s, loss

  key = jax.random.PRNGKey(2)
  for i in range(BC_STEPS):
    key, k = jax.random.split(key)
    params, opt_state, loss = train_step(params, opt_state, k)
    if i % 500 == 0 or i == BC_STEPS - 1:
      print(f"  bc step {i}: mse {float(loss):.5f}")

  model.save_params(OUT_PATH, (norm, jax.device_get(params)))
  print(f"Saved VISION BC warm start to {OUT_PATH}")

  # Closed-loop sanity: deterministic vision rollout from frame 0.
  horizon = min(720, n)
  states, total_rew, _ = fopg_train.vision_video_rollout(
      env,
      (norm, params),
      horizon,
      cam_res=CAM_RES,
      frame_stack=FRAME_STACK,
      depth_scale=DEPTH_SCALE,
      vision_camera="egocentric",
      vision_proprio="full",
      encoder_dim=128,
      actor_hidden=(128, 64, 32),
      normalize_observations=True,
  )
  qs = np.stack([np.asarray(s.data.qpos) for s in states])
  _site_names = {
      "go2": ("FL_foot", "FR_foot", "RL_foot", "RR_foot"),
      "h1": ("left_foot", "right_foot"),
      "g1": ("left_foot", "right_foot"),
  }[ROBOT]
  site_ids = [env._mj_model.site(nm).id for nm in _site_names]
  fz = np.stack([np.asarray(s.data.site_xpos)[site_ids, 2] for s in states])
  stance = (fz < {"go2": 0.03, "h1": 0.03, "g1": 0.05}[ROBOT])[20:].astype(float)

  def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")

  if ROBOT == "go2":
    print(
        f"VISION BC closed-loop: survived {len(qs) - 1}/{horizon}, "
        f"dx {qs[-1, 0] - qs[0, 0]:+.2f} m, z_med {np.median(qs[:, 2]):.3f}, "
        f"reward {float(total_rew):.0f}, "
        f"FL-RR {corr(stance[:, 0], stance[:, 3]):+.2f}, "
        f"FR-RL {corr(stance[:, 1], stance[:, 2]):+.2f}, "
        f"FL-FR {corr(stance[:, 0], stance[:, 1]):+.2f} (trot: +, +, -)"
    )
  else:
    print(
        f"VISION BC closed-loop: survived {len(qs) - 1}/{horizon}, "
        f"dx {qs[-1, 0] - qs[0, 0]:+.2f} m, z_med {np.median(qs[:, 2]):.3f}, "
        f"reward {float(total_rew):.0f}, "
        f"L-R {corr(stance[:, 0], stance[:, 1]):+.2f} (alternating: -)"
    )


if __name__ == "__main__":
  main()
