"""DIAL-MPC-style node-trajectory controller for Playground-API envs.

The sampling planner behind everything in this project: reference
generation (scripts/play_go2_sampling.py) and in-loop teacher queries
during policy training (training/dial_refine.py). Zeroth-order: samples N
action node trajectories around the current plan, rolls them out with
env.step, and softmax-reweights by mean reward (DIAL-MPC's reverse
diffusion).
"""

from __future__ import annotations

import functools
from typing import Dict

import jax
import jax.numpy as jp
from jax_cosmo.scipy.interpolate import InterpolatedUnivariateSpline

from mujoco_playground._src import mjx_env


def rollout_us(
    step_env,
    state: mjx_env.State,
    us: jax.Array,
) -> jax.Array:
  def step_fn(carry: mjx_env.State, action: jax.Array):
    next_state = step_env(carry, action)
    return next_state, next_state.reward

  _, rewards = jax.lax.scan(step_fn, state, us)
  return rewards


class DialNodeController:
  """DIAL-MPC-style node trajectory controller for Playground states."""

  def __init__(
      self,
      env,
      num_samples: int,
      hsample: int,
      hnode: int,
      temperature: float,
      horizon_diffuse_factor: float,
      traj_diffuse_factor: float,
  ):
    self.env = env
    self.nu = env.action_size
    self.num_samples = num_samples
    self.hsample = hsample
    self.hnode = hnode
    self.temperature = temperature
    self.traj_diffuse_factor = traj_diffuse_factor
    self.node_spline_order = 2 if hnode >= 2 else 1
    self.u_spline_order = 2 if hsample >= 2 else 1

    self.sigma_control = (
        horizon_diffuse_factor ** jp.arange(hnode + 1, dtype=jp.float32)[::-1]
    )
    self.step_us = jp.linspace(0.0, env.dt * hsample, hsample + 1)
    self.step_nodes = jp.linspace(0.0, env.dt * hsample, hnode + 1)

    self.rollout_us = jax.jit(functools.partial(rollout_us, self.env.step))
    self.rollout_us_vmap = jax.jit(jax.vmap(self.rollout_us, in_axes=(None, 0)))
    self.node2u_vmap = jax.jit(jax.vmap(self.node2u, in_axes=1, out_axes=1))
    self.u2node_vmap = jax.jit(jax.vmap(self.u2node, in_axes=1, out_axes=1))
    self.node2u_vvmap = jax.jit(jax.vmap(self.node2u_vmap, in_axes=0))

  @functools.partial(jax.jit, static_argnums=(0,))
  def node2u(self, nodes: jax.Array) -> jax.Array:
    spline = InterpolatedUnivariateSpline(
        self.step_nodes, nodes, k=self.node_spline_order
    )
    return spline(self.step_us)

  @functools.partial(jax.jit, static_argnums=(0,))
  def u2node(self, us: jax.Array) -> jax.Array:
    spline = InterpolatedUnivariateSpline(
        self.step_us, us, k=self.u_spline_order
    )
    return spline(self.step_nodes)

  @functools.partial(jax.jit, static_argnums=(0,))
  def reverse_once(
      self,
      state: mjx_env.State,
      rng: jax.Array,
      ybar: jax.Array,
      noise_scale: jax.Array,
  ) -> tuple[jax.Array, jax.Array, Dict[str, jax.Array]]:
    rng, sample_rng = jax.random.split(rng)
    eps = jax.random.normal(
        sample_rng, (self.num_samples, self.hnode + 1, self.nu)
    )
    y0s = eps * noise_scale[None, :, None] + ybar
    y0s = y0s.at[:, 0].set(ybar[0])
    y0s = jp.concatenate([y0s, ybar[None]], axis=0)
    y0s = jp.clip(y0s, -1.0, 1.0)

    us = self.node2u_vvmap(y0s)
    rewardss = self.rollout_us_vmap(state, us)
    scores = rewardss.mean(axis=-1)
    # Diverged sample rollouts (NaN/inf physics) are terrible candidates,
    # not poison: give them the worst finite score so the softmax weights
    # them ~0 instead of turning the whole update NaN.
    finite = jp.isfinite(scores)
    worst = jp.min(jp.where(finite, scores, jp.inf))
    worst = jp.where(jp.isfinite(worst), worst, -1e6)
    scores = jp.where(finite, scores, worst)
    nominal_score = scores[-1]
    score_std = jp.maximum(scores.std(), 1e-6)
    logp = (scores - nominal_score) / score_std / self.temperature
    weights = jax.nn.softmax(logp)
    ybar = jp.einsum("n,nij->ij", weights, y0s)
    info = {
        "scores": scores,
        "best_score": jp.max(scores),
        "mean_score": jp.mean(scores),
        "nominal_score": nominal_score,
    }
    return rng, ybar, info

  @functools.partial(jax.jit, static_argnums=(0,))
  def shift(self, ybar: jax.Array) -> jax.Array:
    us = self.node2u_vmap(ybar)
    us = jp.roll(us, -1, axis=0)
    us = us.at[-1].set(jp.zeros(self.nu))
    return self.u2node_vmap(us)
