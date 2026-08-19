"""Training configs for the Go2SampleAPG env (extracted from the fork's
mujoco_playground/config/locomotion_params.py)."""

from typing import Optional

from ml_collections import config_dict


def brax_apg_config(
    env_name: str = "Go2SampleAPG", unused_impl: Optional[str] = None
) -> config_dict.ConfigDict:
  """Returns the tuned Brax APG config for Go2SampleAPG."""
  if env_name not in ("Go2SampleAPG",):
    raise ValueError(f"Unsupported env: {env_name}")

  return config_dict.create(
      num_evals=10 + 1,
      episode_length=240,
      policy_updates=1500,
      # 128 ctrl-steps = 2.56 s, long enough for APG to backprop one full
      # takeoff->apex->landing->settle jump cycle for credit assignment.
      horizon_length=20,
      num_envs=64,
      num_eval_envs=64,
      use_float64=True,
      normalize_observations=True,
      action_repeat=1,
      learning_rate=1e-4,
      # APG gradients through contact transitions can spike by 4+ orders of
      # magnitude (observed grad_norm up to 18k on Go2 jumps); clip globally
      # to 1.0 so a single bad batch can't blow up the policy.
      max_gradient_norm=1.0,
      network_factory=config_dict.create(
          hidden_layer_sizes=(256, 128),
      ),
  )


def fopg_config(
    env_name: str = "Go2SampleAPG", unused_impl: Optional[str] = None
) -> config_dict.ConfigDict:
  """First-order policy gradient (fopg) config for Go2SampleAPG.

  A JAX port of the D.VA update (fopg_train.py): H=32 BPTT window with
  TD-lambda(0.95) asymmetric critic, actor/critic lr 2e-3 with linear
  decay, target-critic Polyak alpha=0.2, Adam betas (0.7, 0.95), grad-norm
  clip 1.0. num_envs=64 and max_epochs=1000 are chosen for sample parity
  with the brax-APG baseline (1500 updates x 64 envs x 20 steps = 1.92M vs
  1000 x 64 x 32 = 2.05M).
  """
  # H1SampleAPG shares the recipe: the trainer is morphology-agnostic
  # (actor/critic sizes derive from the env) and the humanoid task starts
  # from the validated Go2 hyperparameters, tuning via fopg_overrides.
  if env_name not in ("Go2SampleAPG", "H1SampleAPG", "G1SampleAPG"):
    raise ValueError(f"Unsupported env for fopg: {env_name}")

  return config_dict.create(
      episode_length=240,
      max_epochs=1000,
      horizon_length=32,
      num_envs=64,
      num_evals=10 + 1,
      num_eval_envs=64,
      action_repeat=1,
      actor_lr=2e-3,
      critic_lr=2e-3,
      lr_schedule="linear",
      betas=(0.7, 0.95),
      gamma=0.99,
      td_lambda=0.95,
      target_critic_alpha=0.2,
      critic_iterations=16,
      num_batch=4,
      rew_scale=1.0,
      grad_norm=1.0,
      truncate_grads=True,
      normalize_observations=True,
      actor_hidden=(128, 64, 32),
      critic_hidden=(64, 64),
      actor_logstd_init=-1.0,
      deterministic_eval=True,
      scramble_time=True,
      # Redraw per-episode reset randomness (RSI frame, reference-ensemble
      # member, injection noise) at eval-block boundaries; without it the
      # full_reset=False autoreset replays num_envs fixed reset tuples all
      # run. Off by default for parity with earlier runs.
      reset_envs_per_block=False,
      # In-loop DIAL refinement (fopg_train + dial_refine): anneal H-step
      # segments from student-visited states each eval block, keep-gate on
      # the env's own reward, distill via an annealed aux BC actor term.
      # keep_threshold is in mean-per-step-reward units (trot_online ceiling
      # is 24/step with joint_tracking=6).
      refine_enable=False,
      refine_num_samples=64,
      refine_hsample=25,
      refine_hnode=5,
      refine_num_diffuse=2,
      refine_temperature=0.1,
      refine_sigma_scale=0.1,
      refine_horizon_diffuse_factor=1.0,
      refine_traj_diffuse_factor=0.5,
      refine_envs=16,
      # Extra refiner seeds harvested from a DETERMINISTIC corridor-free
      # rollout from frame 0 (the gate's state distribution); improvement-
      # only keep gate. 0 disables; state mode only.
      refine_free_envs=0,
      # Cap on the stratified free-seed times (concentrate teacher
      # supervision on the window where free rollouts diverge).
      refine_free_tmax=100000,
      refine_keep_threshold=0.0,
      refine_keep_margin=0.0,
      aux_bc_weight=1.0,
      seed=0,
      actor_obs_key="state",
      critic_obs_key="state",
      # Vision mode (egocentric depth + proprio actor; state critic). The
      # renderer is the MJX-Warp twin-data pipeline owned by the trainer;
      # the env stays pixel-free. Requires num_eval_envs == num_envs.
      vision=False,
      cam_res=(64, 64),  # (width, height), render-context convention
      frame_stack=3,
      depth_scale=3.0,
      vision_camera="egocentric",
      vision_proprio="full",
      encoder_dim=128,
  )
