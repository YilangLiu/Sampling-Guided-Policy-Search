"""In-loop DIAL refinement: anneal policy rollouts into slightly better
reference-tracking segments.

The refiner is the "in-loop teacher query" the README roadmap describes,
with a trust-region twist: instead of planning from scratch, the DIAL
anneal is SEEDED with the current policy's own H-step action sequence
(state mode) so the refined segment is a local improvement on what the
student already does — trackable by construction. Segments are scored by
the training env's OWN reward (Go2SampleAPG.step tracks the loaded
reference at the state's own step counter), so no second reward
implementation exists, and are keep-gated on absolute per-step score and
improvement over the seed.

Consumed by fopg_train.train(refine_enable=True, ...) which distills the
accepted (obs, action) pairs through an annealed auxiliary BC term in the
actor update.

Hazards handled here (lessons from the DIAL recovery-harvest tooling):
- states are rebuilt from (qpos, qvel, step, ref_idx, last_action) via the
  raw env template, so wrapper info (EpisodeWrapper 'steps', autoreset
  caches) never enters the planner scan and the env's steps==0 resync
  branch cannot fire;
- reset/step dtype skew under x64 is fixed by casting the start states to
  env.step's output dtype tree (lax.scan carry requirement);
- airborne starts get the penetration clamp (min(contact.dist) <= 0 only).

The refiner rolls the NOMINAL model (no domain randomization) with
whatever pert/reset2ref config the passed env has — pass a kick-free env.
"""

from typing import Callable, Optional

import jax
import jax.numpy as jp
from mujoco import mjx

from sgps.planning import dial


class DialRefiner:
  """Batched DIAL refinement of H-step segments from arbitrary env states."""

  def __init__(
      self,
      environment,
      *,
      num_samples: int = 64,
      hsample: int = 25,
      hnode: int = 5,
      num_diffuse: int = 2,
      temperature: float = 0.1,
      sigma_scale: float = 0.1,
      horizon_diffuse_factor: float = 1.0,
      traj_diffuse_factor: float = 0.5,
      keep_threshold: float = 0.0,
      keep_margin: float = 0.0,
      # policy_fn(actor_params, normalizer, obs) -> action in [-1, 1];
      # None => zero-seeded anneal (vision mode v1).
      policy_fn: Optional[Callable] = None,
  ):
    self.env = environment
    self.hsample = hsample
    self.num_diffuse = num_diffuse
    self.sigma_scale = sigma_scale
    self.keep_threshold = keep_threshold
    self.keep_margin = keep_margin
    self.policy_fn = policy_fn
    self.controller = dial.DialNodeController(
        environment,
        num_samples=num_samples,
        hsample=hsample,
        hnode=hnode,
        temperature=temperature,
        horizon_diffuse_factor=horizon_diffuse_factor,
        traj_diffuse_factor=traj_diffuse_factor,
    )

    self._template = jax.jit(environment.reset)(jax.random.PRNGKey(0))
    step_shape = jax.eval_shape(
        environment.step,
        self._template,
        jp.zeros(environment.action_size, dtype=self._template.obs.dtype),
    )
    self._step_dtypes = jax.tree.map(lambda x: x.dtype, step_shape)
    self._refine_jit = jax.jit(self._refine)

  # ------------------------------------------------------------- state prep

  def _cast_like_step(self, state):
    return jax.tree.map(
        lambda x, dt: x.astype(dt) if hasattr(x, "astype") else x,
        state,
        self._step_dtypes,
    )

  def _make_start(self, qpos, qvel, step, ref_idx, last_action):
    env = self.env
    data = self._template.data.replace(qpos=qpos, qvel=qvel)
    data = mjx.forward(env.mjx_model, data)
    # Penetration clamp (airborne states must not teleport down).
    pen = jp.minimum(jp.min(data.contact.dist), 0.0)
    data = data.replace(qpos=data.qpos.at[2].add(-pen))
    data = mjx.forward(env.mjx_model, data)
    info = dict(self._template.info)
    info["step"] = step.astype(self._template.info["step"].dtype)
    info["ref_idx"] = ref_idx.astype(jp.int32)
    info["last_action"] = last_action
    obs = env._get_obs(data, info)
    state = self._template.replace(
        data=data,
        obs=obs,
        info=info,
        reward=jp.zeros_like(self._template.reward),
        done=jp.zeros_like(self._template.done),
    )
    return self._cast_like_step(state)

  # -------------------------------------------------------------- rollouts

  def _rollout_collect(self, state, us):
    """Roll an action sequence; returns per-step (obs, qpos, qvel, reward).

    Pairs convention: (obs_t, us[t]) with obs_t observed BEFORE us[t] is
    applied; qpos/qvel are also pre-step (for depth rendering of pair t).
    """

    def body(st, a):
      out = (st.obs, st.data.qpos, st.data.qvel)
      nst = self.env.step(st, a)
      return nst, (out, nst.reward)

    _, ((obs, qpos, qvel), rew) = jax.lax.scan(body, state, us)
    return obs, qpos, qvel, rew

  def _seed_us(self, state, actor_params, normalizer, rng):
    if self.policy_fn is None:
      return jp.zeros(
          (self.hsample + 1, self.env.action_size), dtype=state.obs.dtype
      )

    def body(st, _):
      a = self.policy_fn(actor_params, normalizer, st.obs).astype(
          st.obs.dtype
      )
      nst = self.env.step(st, a)
      return nst, a

    _, us = jax.lax.scan(body, state, None, length=self.hsample + 1)
    return us

  # ----------------------------------------------------------------- refine

  def _refine_one(self, rng, actor_params, normalizer, state):
    ctrl = self.controller
    us_seed = self._seed_us(state, actor_params, normalizer, rng)
    ybar = ctrl.u2node_vmap(us_seed)

    # Per-iteration node noise, harvester convention: sigma_scale scales the
    # whole schedule (refinement wants LOW noise), traj_diffuse_factor decays
    # it across the num_diffuse anneal iterations.
    factors = (
        self.sigma_scale
        * ctrl.sigma_control[None, :]
        * (
            ctrl.traj_diffuse_factor
            ** jp.arange(self.num_diffuse, dtype=jp.float32)[:, None]
        )
    )

    def body(carry, factor):
      rng_, ybar_ = carry
      rng_, ybar_, info = ctrl.reverse_once(state, rng_, ybar_, factor)
      return (rng_, ybar_), info["nominal_score"]

    (rng, ybar), nominal_scores = jax.lax.scan(body, (rng, ybar), factors)
    seed_score = nominal_scores[0]  # score of the unperturbed seed plan

    us_ref = ctrl.node2u_vmap(ybar)
    obs, qpos, qvel, rew = self._rollout_collect(state, us_ref)
    refined_score = rew.mean()
    keep = (refined_score >= self.keep_threshold) & (
        refined_score >= seed_score + self.keep_margin
    )
    return {
        "obs": obs,
        "qpos": qpos,
        "qvel": qvel,
        "acts": us_ref,
        "keep": keep,
        "seed_score": seed_score,
        "refined_score": refined_score,
    }

  def _refine(self, rng, actor_params, normalizer, qpos, qvel, step, ref_idx,
              last_action):
    starts = jax.vmap(self._make_start)(qpos, qvel, step, ref_idx, last_action)
    rngs = jax.random.split(rng, qpos.shape[0])
    return jax.vmap(
        self._refine_one, in_axes=(0, None, None, 0)
    )(rngs, actor_params, normalizer, starts)

  def refine(self, rng, actor_params, normalizer, qpos, qvel, step, ref_idx,
             last_action):
    """Batched refinement. All array args have leading dim B.

    Returns dict of arrays: obs (B, H+1, obs_dim), qpos/qvel (B, H+1, ...),
    acts (B, H+1, nu), keep (B,), seed_score (B,), refined_score (B,).
    """
    return self._refine_jit(
        rng, actor_params, normalizer, qpos, qvel, step, ref_idx, last_action
    )
