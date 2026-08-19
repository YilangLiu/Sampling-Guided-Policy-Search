"""Run sampling-based inference for Go2 tasks (sequential jump or trotting)."""

from __future__ import annotations

import argparse
import functools
import os
import time
from pathlib import Path
from typing import Dict, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
# TF32 matmul kernels (Hopper default) destabilize the f32 MJX contact
# solver: on an H200, ~3% of DIAL sample rollouts went NaN from the home
# pose while the same code was NaN-free on an Ada card. Force full f32.
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
# os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")
# os.environ.setdefault("JAX_LOG_COMPILES", "0")

import jax
import jax.numpy as jp
from jax_cosmo.scipy.interpolate import InterpolatedUnivariateSpline
import mediapy as media
import numpy as np
from tqdm import tqdm

from mujoco_playground._src import mjx_env
from sgps.envs import go2_sampling
from sgps.planning.dial import DialNodeController


TASKS = {
    "seq_jump": (
        go2_sampling.default_seq_jump_config,
        go2_sampling.Go2SeqJump,
        "go2_seq_jump_sampling.mp4",
    ),
    "trot": (
        go2_sampling.default_trot_config,
        go2_sampling.Go2Trot,
        "go2_trot_sampling.mp4",
    ),
}


def render_rollout(
    env: go2_sampling._Go2DialBase,
    states: Sequence[mjx_env.State],
    output_path: Path,
    render_every: int,
    width: int,
    height: int,
) -> None:
  traj = list(states)[::render_every]
  fps = 1.0 / (env.dt * render_every)
  frames = env.render(traj, height=height, width=width, camera="track")
  media.write_video(output_path.as_posix(), frames, fps=fps)
  print(f"Saved rollout video to {output_path} ({len(frames)} frames at {fps:.1f} FPS).")


def save_reference_rollout(
    env: go2_sampling._Go2DialBase,
    states: Sequence[mjx_env.State],
    actions: Sequence[jax.Array],
    rewards: Sequence[jax.Array],
    output_path: Path,
) -> None:
  output_path.parent.mkdir(parents=True, exist_ok=True)
  qpos = np.asarray(jax.device_get(jp.stack([state.data.qpos for state in states])))
  qvel = np.asarray(jax.device_get(jp.stack([state.data.qvel for state in states])))
  base_xpos = np.asarray(
      jax.device_get(jp.stack([state.data.xpos[env._torso_body_id] for state in states]))
  )
  feet_xpos = np.asarray(
      jax.device_get(jp.stack([state.data.site_xpos[env._feet_site_ids] for state in states]))
  )
  action_arr = (
      np.asarray(jax.device_get(jp.stack(actions)))
      if actions
      else np.zeros((0, env.action_size), dtype=np.float32)
  )
  reward_arr = (
      np.asarray(jax.device_get(jp.stack(rewards)))
      if rewards
      else np.zeros((0,), dtype=np.float32)
  )
  np.savez(
      output_path,
      qpos=qpos,
      qvel=qvel,
      actions=action_arr,
      rewards=reward_arr,
      base_xpos=base_xpos,
      feet_xpos=feet_xpos,
      dt=np.array(env.dt),
  )
  print(
      "Saved APG reference rollout to "
      f"{output_path} (qpos={qpos.shape}, qvel={qvel.shape})."
  )


def run(args: argparse.Namespace) -> mjx_env.State:
  if args.task not in TASKS:
    raise ValueError(f"Unknown task '{args.task}'. Choose from {sorted(TASKS)}.")
  cfg_fn, env_cls, _ = TASKS[args.task]
  env_cfg = cfg_fn()
  env_cfg.impl = args.impl
  env_cfg.episode_length = args.num_steps + 1
  env = env_cls(config=env_cfg)

  reset_env = jax.jit(env.reset)
  step_env = jax.jit(env.step)

  rng = jax.random.PRNGKey(args.seed)
  rng, reset_rng = jax.random.split(rng)
  state = reset_env(reset_rng)
  if args.start_x != 0.0:
    # Shift the spawn toward the goal so the
    # sampler produces a gentler motion (e.g. quasi-static instead of a lunge).
    from mujoco import mjx as _mjx  # pylint: disable=g-import-not-at-top

    data = state.data.replace(qpos=state.data.qpos.at[0].set(args.start_x))
    state = state.replace(data=_mjx.forward(env.mjx_model, data))
  controller = DialNodeController(
      env=env,
      num_samples=args.num_samples,
      hsample=args.hsample,
      hnode=args.hnode,
      temperature=args.temperature,
      horizon_diffuse_factor=args.horizon_diffuse_factor,
      traj_diffuse_factor=args.traj_diffuse_factor,
  )

  def reverse_scan(carry, factor):
    rng, ybar, state = carry
    rng, ybar, info = controller.reverse_once(state, rng, ybar, factor)
    return (rng, ybar, state), info

  ybar = jp.zeros((args.hnode + 1, env.action_size))
  rollout = [state]
  rews = []
  actions = []
  print(
      f"Starting Go2 '{args.task}' sampling rollout "
      f"(steps={args.num_steps}, samples={args.num_samples}, "
      f"Hsample={args.hsample}, Hnode={args.hnode})."
  )
  with tqdm(range(args.num_steps), desc="Rollout") as pbar:
    for t in pbar:
      action = ybar[0]
      state = step_env(state, action)
      rollout.append(state)
      rews.append(state.reward)
      actions.append(action)

      ybar = controller.shift(ybar)

      n_diffuse = args.num_diffuse_init if t == 0 else args.num_diffuse
      if t == 0:
        print("Performing JIT on DIAL-MPC")

      t0 = time.time()
      factors = controller.sigma_control * (
          args.traj_diffuse_factor
          ** jp.arange(n_diffuse, dtype=jp.float32)[:, None]
      )
      (rng, ybar, _), _ = jax.lax.scan(
          reverse_scan, (rng, ybar, state), factors
      )
      freq = 1.0 / (time.time() - t0)
      pbar.set_postfix({"rew": f"{state.reward:.2e}", "freq": f"{freq:.2f}"})

  total_reward = float(jp.stack(rews).sum())
  print(f"Total rollout reward: {total_reward:.3f}")
  # Save the reference BEFORE rendering: a renderer/GL failure must not
  # discard a multi-minute sampling rollout.
  if args.reference_output_path:
    save_reference_rollout(
        env=env,
        states=rollout,
        actions=actions,
        rewards=rews,
        output_path=Path(args.reference_output_path),
    )
  render_rollout(
      env=env,
      states=rollout,
      output_path=Path(args.output_path),
      render_every=args.render_every,
      width=args.width,
      height=args.height,
  )
  return state


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--task",
      type=str,
      default="seq_jump",
      choices=sorted(TASKS.keys()),
      help="Which Go2 task to run. 'seq_jump' and 'trot' run the "
      "DIAL-faithful plant and need a dial-mpc source install (see README).",
  )
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--num_steps", type=int, default=300)
  parser.add_argument("--num_samples", type=int, default=2048)
  parser.add_argument("--hsample", type=int, default=20)
  parser.add_argument("--hnode", type=int, default=5)
  parser.add_argument("--num_diffuse", type=int, default=2)
  parser.add_argument("--num_diffuse_init", type=int, default=10)
  parser.add_argument("--temperature", type=float, default=0.05)
  parser.add_argument("--horizon_diffuse_factor", type=float, default=0.9)
  parser.add_argument("--traj_diffuse_factor", type=float, default=0.5)
  parser.add_argument(
      "--start_x",
      type=float,
      default=0.0,
      help="Override the spawn x position (0 = keyframe default).",
  )
  parser.add_argument("--render_every", type=int, default=2)
  parser.add_argument("--width", type=int, default=1920)
  parser.add_argument("--height", type=int, default=1080)
  parser.add_argument("--impl", type=str, default="jax", choices=("jax", "warp"))
  parser.add_argument(
      "--output_path",
      type=str,
      default="",
      help="Video output path. Defaults to a per-task filename if empty.",
  )
  parser.add_argument(
      "--reference_output_path",
      type=str,
      default="",
      help="Optional .npz path for exporting qpos/qvel as an APG reference.",
  )
  args = parser.parse_args()
  if not args.output_path:
    args.output_path = TASKS[args.task][2]
  return args


if __name__ == "__main__":
  final_state = run(parse_args())
  print("Final metrics:", {k: float(v) for k, v in final_state.metrics.items()})
