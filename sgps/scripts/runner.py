import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.8"
os.environ['MUJOCO_GL'] = 'egl'

os.environ['JAX_LOG_COMPILES'] = '0'

import copy
import json
import shutil
import sys
import time

import functools
from pathlib import Path

import jax.numpy as jp
import numpy as np
import jax
from mujoco import mjx
print("JAX Device:", jax.devices())
from jax import config # Analytical gradients work much better with double precision.
# debug_nans makes ANY NaN fatal. Good for pure-APG debugging; wrong for the
# dva trainer, which tolerates transient sim/render NaNs (apply_if_finite
# skips poisoned updates and the env self-heals at truncation). Default: on
# for apg, off for dva; override with SGPS_DEBUG_NANS=0/1.
_debug_nans_default = "1" if os.environ.get("SGPS_ALGO", "apg") == "apg" else "0"
config.update(
    "jax_debug_nans",
    os.environ.get("SGPS_DEBUG_NANS", _debug_nans_default) == "1",
)
config.update("jax_enable_x64", True)
config.update('jax_default_matmul_precision', 'high')

print("jax.devices():", jax.devices())
print("local_device_count:", jax.local_device_count())

from absl import logging
logging.set_verbosity(logging.DEBUG)

from sgps.envs import go2_sample_apg as _sgps_env
from mujoco_playground import wrapper
from sgps.envs import go2_online_ref
from sgps.training import params as locomotion_params

from brax.training.agents.apg import train as apg
# from apg_alg.algorithm import apg  # Local modified APG version # type: ignore
from brax.training.agents.apg import networks as apg_networks

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from brax.envs.wrappers import training as brax_training

from brax.training import acting

from brax.io import model

from brax import envs

from datetime import datetime
import mediapy as media
from tqdm import tqdm

import wandb


def _wandb_mode() -> str:
    """Online only when credentials exist; otherwise offline instead of
    blocking on an interactive login prompt (fresh-machine safety)."""
    if os.environ.get("WANDB_MODE"):
        return os.environ["WANDB_MODE"]
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    try:
        with open(os.path.expanduser("~/.netrc"), encoding="utf-8") as fp:
            if "api.wandb.ai" in fp.read():
                return "online"
    except OSError:
        pass
    print("wandb: no credentials found — logging offline "
          "(set WANDB_API_KEY or WANDB_MODE to override).")
    return "offline"


from sgps.envs import randomize as _sgps_randomize
randomizer = _sgps_randomize.domain_randomize

# Per-task configs live in sgps/cfgs (one YAML per task; see
# sgps/cfgs/__init__.py for the schema and how to add a new gait).
from sgps import cfgs as _sgps_cfgs


def _apply_env_overrides(cfg, overrides):
    """Apply dotted-path overrides to a ConfigDict.

    Example: `_apply_env_overrides(cfg, {"Kp": 30.0, "env.impratio": 50})`
    sets cfg.Kp=30.0 and cfg.env.impratio=50.
    """
    for dotted_key, value in overrides.items():
        target = cfg
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
TASK = os.environ.get("SGPS_TASK", "seq_jump")
_task_cfg = _sgps_cfgs.get_task_config(TASK)

# Robot dispatch: tasks default to the Go2 quadruped; "robot: h1" in the
# task yaml selects the H1 humanoid plant and its online-ref generator.
ROBOT = str(_task_cfg.get("robot", "go2") or "go2")
if ROBOT == "h1":
    from sgps.envs import h1_sample_apg as _robot_env_mod
    from sgps.envs import h1_online_ref as _online_ref
    _EnvClass = _robot_env_mod.H1SampleAPG
    env_name = "H1SampleAPG"
elif ROBOT == "g1":
    from sgps.envs import g1_sample_apg as _robot_env_mod
    from sgps.envs import g1_online_ref as _online_ref
    _EnvClass = _robot_env_mod.G1SampleAPG
    env_name = "G1SampleAPG"
elif ROBOT == "go2":
    _robot_env_mod = _sgps_env
    _online_ref = go2_online_ref
    _EnvClass = _sgps_env.Go2SampleAPG
    env_name = "Go2SampleAPG"
else:
    raise ValueError(
        f"Unknown robot={ROBOT!r} in task '{TASK}' (go2 | h1 | g1)"
    )
# Task-level generator override (e.g. the crate task swaps in the
# push-crate reward/validation module while keeping the robot's env).
_gen_override = str(_task_cfg.get("ref_generator", "") or "")
if _gen_override:
    import importlib
    _online_ref = importlib.import_module(f"sgps.envs.{_gen_override}")

# Trainer selection: "apg" = brax analytic policy gradient (default),
# "fopg" = D.VA decoupled first-order method (JAX port, fopg_train.py) with an
# asymmetric TD-lambda critic and detached-obs actor. Both train the same env
# on the same reference; dva is the state-mode stage of the visual pipeline.
ALGO = os.environ.get("SGPS_ALGO", "apg")
if ALGO == "dva":
    # Backward-compat alias from the mujoco_playground fork; the trainer is
    # the same first-order policy gradient port (fopg_train.py).
    ALGO = "fopg"
if ALGO not in ("apg", "fopg"):
    raise ValueError(
        f"Unknown SGPS_ALGO='{ALGO}'. Supported: apg, fopg"
    )

_ref_override = os.environ.get("SGPS_REFERENCE_PATH")
_ref_default = _task_cfg["reference_path"]
REFERENCE_PATH = (
    Path(_ref_override or _ref_default)
    if (_ref_override or _ref_default)
    else None
)
ONLINE_REFERENCE = bool(_task_cfg.get("online_reference", False))
GENERATE_ONLY = os.environ.get("SGPS_GENERATE_ONLY", "0") == "1"
VALIDATE_REFERENCE = os.environ.get("SGPS_VALIDATE_REFERENCE", "0") == "1"
REFERENCE_VIDEO_PATH = Path(
    os.environ.get("SGPS_REFERENCE_VIDEO_PATH", _task_cfg["reference_video"])
)
LOGDIR = Path(os.environ.get("SGPS_LOGDIR", "logs"))
RUN_SUFFIX = os.environ.get("SGPS_RUN_SUFFIX")
MODEL_PATH_OVERRIDE = os.environ.get("SGPS_MODEL_PATH")

def render_rollout(reset_fn, step_fn, env, batch_size, inference_fn, n_step, render_every, seed=0):
    rng = jax.random.PRNGKey(seed)
    rngs = jax.random.split(rng, batch_size) 
    state = reset_fn(rngs)
    rollout_list = [state]
    rewards = 0.0
    print("Starting rollout...")
    for i in range(n_step):
        act_rng, rng = jax.random.split(rng)
        action, _ = inference_fn(state.obs, act_rng)
        state = step_fn(state, action)
        # state.info['steps'] += 1
        if state.done:
            print(f"Early termination at step {i+1}")
            print(state.info)
            break
        rollout_list.append(state)
        rewards += state.reward
    print(f"Total reward: {float(rewards[0]):.1f}")
    final_state = state
    traj = rollout_list[::render_every]
    fps = 1.0 / (env.dt * render_every)
    frames = env.render(traj, height=480, width=640)
    media.show_video(frames, fps=fps, loop=True)

    return final_state


def validate_reference_motion(env, output_path: Path, render_every: int = 2) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state = env.reset(jax.random.PRNGKey(0))
    data = state.data
    trajectory = []
    ref_steps = range(0, env.l_cycle, render_every)
    for i in tqdm(ref_steps, desc="Building reference video trajectory"):
        data = data.replace(
            qpos=env.kinematic_ref_qpos[i],
            qvel=env.kinematic_ref_qvel[i],
        )
        data = mjx.forward(env.mjx_model, data)
        trajectory.append(state.replace(data=data, reward=0.0, done=0.0))

    fps = 1.0 / (env.dt * render_every)
    print(f"Rendering and writing reference video to {output_path}...")
    frames = env.render(trajectory, height=480, width=640, camera="track")
    media.write_video(output_path.as_posix(), frames, fps=fps)
    print(
        f"Saved loaded reference validation video to {output_path} "
        f"({len(frames)} frames at {fps:.1f} FPS)."
    )

if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_name = (
        f"{env_name}-{TASK}-{timestamp}"
        if ALGO == "apg"
        else f"{env_name}-{TASK}-{ALGO}-{timestamp}"
    )
    if RUN_SUFFIX is not None:
        exp_name += f"-{RUN_SUFFIX}"
    logdir = LOGDIR.resolve() / exp_name
    ckpt_path = logdir / "checkpoints"
    ckpt_path.mkdir(parents=True, exist_ok=True)
    print(f"Experiment name: {exp_name}")
    print(f"Logs are being stored in: {logdir}")
    print(f"Checkpoint path: {ckpt_path}")

    apg_env_cfg = _robot_env_mod.default_config()
    apg_env_cfg['env']['reset2ref'] = False
    apg_env_cfg['env']['reference_state_init'] = True
    apg_env_cfg['env']['reference_loop'] = _task_cfg["reference_loop"]
    apg_env_cfg['pert_config']['enable'] = True
    apg_env_cfg['pert_config']['velocity_kick'] = [0.0, 3.0]
    apg_env_cfg['env']['impratio'] = 100
    # Task-specific env overrides (e.g. Kp/Kd for trot match dial-mpc).
    _apply_env_overrides(apg_env_cfg, _task_cfg["env_overrides"])
    # Ad-hoc env overrides on top of the task defaults, mirroring
    # SGPS_FOPG_OVERRIDES: dotted-path JSON, e.g.
    # SGPS_ENV_OVERRIDES='{"env.rsi_min_frame": 12, "env.rsi_max_frame": 60}'
    # (used e.g. for reverse-curriculum stages over the RSI window).
    _env_overrides = os.environ.get("SGPS_ENV_OVERRIDES")
    if _env_overrides:
        _env_overrides = json.loads(_env_overrides)
        print(f"Applying SGPS_ENV_OVERRIDES: {_env_overrides}")
        _apply_env_overrides(apg_env_cfg, _env_overrides)

    if ONLINE_REFERENCE and REFERENCE_PATH is not None and not REFERENCE_PATH.exists():
        # An explicit reuse path that doesn't exist is a user error (likely a
        # typo) — don't silently pay for a fresh generation on a different
        # reference than the one asked for.
        raise FileNotFoundError(
            f"SGPS_REFERENCE_PATH points to a missing file: "
            f"{REFERENCE_PATH}"
        )
    if ONLINE_REFERENCE and REFERENCE_PATH is None:
        # Stage-1 online reference: run the DIAL-MPC sampler on the training
        # model at startup. gen_cfg has no reference_path set, so the env
        # falls back to the (unused) cosine reference during generation.
        gen_cfg = copy.deepcopy(apg_env_cfg)
        gen_env = _EnvClass(config=gen_cfg)
        # Task-level generator overrides (gait, default_vx, num_steps, ...)
        # on top of the trot defaults — this is where canter/gallop task
        # configs pick their gait.
        gen_config = _online_ref.default_gen_config()
        for _gk, _gv in _task_cfg.get("gen_overrides", {}).items():
            if _gk not in gen_config:
                raise KeyError(f"Unknown gen_overrides key: {_gk}")
            gen_config[_gk] = _gv
        generator = _online_ref.OnlineReferenceGenerator(gen_env, gen_config)
        gen_seed = int(os.environ.get("SGPS_GEN_SEED", "0"))
        print(
            f"Generating online reference on the training model "
            f"(N={generator.num_samples}, Hsample={generator.hsample}, "
            f"steps={generator.cfg.num_steps}, seed={gen_seed})..."
        )
        gen_t0 = time.time()
        gen_qpos, gen_qvel, gen_rews, gen_acts = generator.generate(
            jax.random.PRNGKey(gen_seed)
        )
        # Save before validating so a rejected trajectory stays inspectable.
        # actions are the sampler's executed controls in the policy's own
        # units — the BC warm-start targets (bc_trot_warmstart.py).
        REFERENCE_PATH = logdir / "generated_reference.npz"
        np.savez(
            REFERENCE_PATH,
            qpos=gen_qpos,
            qvel=gen_qvel,
            rewards=gen_rews,
            actions=gen_acts,
            dt=np.array(gen_env.dt),
        )
        print(
            f"Generated reference in {time.time() - gen_t0:.0f} s "
            f"(mean task reward {gen_rews.mean():.3f}), saved to "
            f"{REFERENCE_PATH}"
        )
        gen_stats = _online_ref.validate_reference(
            gen_qpos, gen_qvel, float(gen_env.dt)
        )
        print(f"Reference validation passed: {gen_stats}")

    if REFERENCE_PATH is None:
        raise ValueError(
            f"Task '{TASK}' has no reference path and online_reference is "
            "not enabled."
        )
    if ONLINE_REFERENCE:
        # Keep the run self-contained: eval resolves
        # <run_dir>/generated_reference.npz, so a reused reference is copied
        # into this run's directory.
        _canonical_ref = logdir / "generated_reference.npz"
        if REFERENCE_PATH.resolve() != _canonical_ref.resolve():
            shutil.copy2(REFERENCE_PATH, _canonical_ref)
            REFERENCE_PATH = _canonical_ref
    apg_env_cfg['env']['reference_path'] = REFERENCE_PATH.as_posix()
    if REFERENCE_PATH.exists():
        with np.load(REFERENCE_PATH) as ref:
            _ref_qpos = ref["qpos"]
            # Reference ensembles (recovery demonstrations) are stored
            # [M, T, nq]; single references are [T, nq].
            ref_len = int(
                _ref_qpos.shape[1] if _ref_qpos.ndim == 3 else _ref_qpos.shape[0]
            )
            apg_env_cfg['episode_length'] = min(
                _task_cfg["max_episode_length"], ref_len - 1
            )
    else:
        _hint = (
            f"Generate the raw rollout with `python "
            f"sgps/scripts/play_go2_sampling.py --task {TASK} "
            f"--reference_output_path <path>.npz` and convert it to "
            f"playground joint order with "
            f"`python sgps/utils/fix_reference_leg_order.py`."
        )
        raise FileNotFoundError(
            f"Sampling reference not found: {REFERENCE_PATH}. {_hint}"
        )
    print(
        f"Training {env_name} on task='{TASK}': reference={REFERENCE_PATH}, "
        f"loop={apg_env_cfg['env']['reference_loop']}, "
        f"episode_length={apg_env_cfg['episode_length']}, "
        f"Kp={apg_env_cfg['Kp']}, Kd={apg_env_cfg['Kd']}, "
        f"ctrl_dt={apg_env_cfg['ctrl_dt']}, sim_dt={apg_env_cfg['sim_dt']}."
    )

    env = _EnvClass(config=apg_env_cfg)
    # Eval must measure imitation quality, not kick robustness: keep the eval
    # env identical except for perturbations. (Domain randomization is still
    # applied to eval inside brax's apg.train; acceptable for now.)
    eval_env_cfg = copy.deepcopy(apg_env_cfg)
    eval_env_cfg['pert_config']['enable'] = False
    eval_env = _EnvClass(config=eval_env_cfg)
    if VALIDATE_REFERENCE or GENERATE_ONLY:
        ref_video_path = (
            logdir / _task_cfg["reference_video"]
            if GENERATE_ONLY
            else REFERENCE_VIDEO_PATH
        )
        validate_reference_motion(env, ref_video_path)
    if GENERATE_ONLY:
        print("SGPS_GENERATE_ONLY=1 — exiting before training.")
        sys.exit(0)

    if ALGO == "fopg":
        from sgps.training import fopg_train

        fopg_params = locomotion_params.fopg_config(env_name)
        fopg_params["episode_length"] = int(apg_env_cfg["episode_length"])

        def _apply_fopg_overrides(overrides, source):
            for _k, _v in overrides.items():
                if _k not in fopg_params:
                    raise KeyError(f"Unknown {source} key: {_k}")
                fopg_params[_k] = (
                    tuple(_v)
                    if isinstance(fopg_params[_k], (tuple, list))
                    else _v
                )

        # Task-level trainer recipe from the cfg yaml, then ad-hoc sweep
        # overrides from the environment on top (env var wins). Values are
        # recorded in training_params.json like everything else.
        _task_fopg = _task_cfg.get("fopg_overrides") or {}
        if _task_fopg:
            print(f"Applying task fopg_overrides: {_task_fopg}")
            _apply_fopg_overrides(_task_fopg, "task fopg_overrides")
        _fopg_overrides = os.environ.get("SGPS_FOPG_OVERRIDES")
        if _fopg_overrides:
            _apply_fopg_overrides(
                json.loads(_fopg_overrides), "SGPS_FOPG_OVERRIDES"
            )

        with open(ckpt_path / "config.json", "w", encoding="utf-8") as fp:
            json.dump(apg_env_cfg.to_dict(), fp, indent=4)
        with open(
            ckpt_path / "training_params.json", "w", encoding="utf-8"
        ) as fp:
            json.dump({"algo": "fopg", **fopg_params.to_dict()}, fp, indent=4)
        print(f"fopg params: {fopg_params}")

        wandb.init(project="sgps", name=exp_name, mode=_wandb_mode())

        num_evals_after_init = max(fopg_params["num_evals"] - 1, 1)
        epochs_per_eval = fopg_params["max_epochs"] // num_evals_after_init
        steps_per_eval = (
            epochs_per_eval
            * fopg_params["num_envs"]
            * fopg_params["horizon_length"]
            * fopg_params["action_repeat"]
        )

        def progress_fopg(it, metrics):
            wandb.log(metrics, step=it * steps_per_eval)
            line = (
                f"[fopg eval {it}] steps={it * steps_per_eval} "
                f"eval/episode_reward="
                f"{float(metrics['eval/episode_reward']):.1f} "
                f"+- {float(metrics['eval/episode_reward_std']):.1f}"
            )
            if "refine/accept_rate" in metrics:
                line += (
                    f" | refine acc={metrics['refine/accept_rate']:.2f}"
                    f" gain={metrics['refine/score_gain']:+.2f}"
                    f" bc_w={metrics['refine/aux_bc_weight']:.2f}"
                    f" bc_loss={metrics['training/aux_bc_loss']:.4f}"
                )
            print(line)

        def checkpoint_fopg(steps, params):
            model.save_params((ckpt_path / str(steps)).as_posix(), params)

        # Optional warm start (e.g. a behavior-cloned actor):
        # SGPS_FOPG_RESTORE=<path to (normalizer, actor_params) file>.
        _restore_path = os.environ.get("SGPS_FOPG_RESTORE")
        _restore_params = (
            model.load_params(_restore_path) if _restore_path else None
        )
        if _restore_path:
            print(f"Warm-starting actor from {_restore_path}")

        train_t0 = time.time()
        make_policy, fopg_final_params, fopg_metrics = fopg_train.train(
            environment=env,
            eval_env=eval_env,
            randomization_fn=randomizer,
            progress_fn=progress_fopg,
            checkpoint_fn=checkpoint_fopg,
            restore_params=_restore_params,
            **fopg_params.to_dict(),
        )
        wandb.finish()
        print(f"fopg training finished in {time.time() - train_t0:.0f} s.")

        total_steps = (
            fopg_params["max_epochs"]
            * fopg_params["num_envs"]
            * fopg_params["horizon_length"]
            * fopg_params["action_repeat"]
        )
        model.save_params(
            (ckpt_path / str(total_steps)).as_posix(), fopg_final_params
        )
        print(f"Saved fopg policy params to {ckpt_path / str(total_steps)}.")

        # Render the deterministic policy on the kick-free eval env.
        if fopg_params["vision"]:
            rollout, video_reward, depth_frames = (
                fopg_train.vision_video_rollout(
                    eval_env,
                    fopg_final_params,
                    int(apg_env_cfg["episode_length"]),
                    cam_res=tuple(fopg_params["cam_res"]),
                    frame_stack=int(fopg_params["frame_stack"]),
                    depth_scale=float(fopg_params["depth_scale"]),
                    vision_camera=fopg_params["vision_camera"],
                    vision_proprio=fopg_params["vision_proprio"],
                    encoder_dim=int(fopg_params["encoder_dim"]),
                    actor_hidden=tuple(fopg_params["actor_hidden"]),
                    normalize_observations=bool(
                        fopg_params["normalize_observations"]
                    ),
                )
            )
            np.save(logdir / "eval_depth_frames.npy", depth_frames)
            print(f"Saved policy-view depth stream to {logdir}/eval_depth_frames.npy")
        else:
            inference_fn = jax.jit(
                make_policy(fopg_final_params, deterministic=True)
            )
            jit_reset = jax.jit(eval_env.reset)
            jit_step = jax.jit(eval_env.step)
            state = jit_reset(jax.random.PRNGKey(0))
            rollout = [state]
            video_rng = jax.random.PRNGKey(1)
            video_reward = 0.0
            for _ in tqdm(
                range(int(apg_env_cfg["episode_length"])), desc="Eval rollout"
            ):
                video_rng, act_rng = jax.random.split(video_rng)
                action, _ = inference_fn(state.obs, act_rng)
                state = jit_step(state, action)
                rollout.append(state)
                video_reward += float(state.reward)
                if bool(state.done):
                    print(
                        f"Eval rollout terminated early at step {len(rollout) - 1}."
                    )
                    break
        print(f"Eval rollout total reward: {video_reward:.1f}")
        render_every = 2
        frames = eval_env.render(
            rollout[::render_every], height=480, width=640, camera="track"
        )
        video_path = logdir / f"eval_{TASK}_fopg.mp4"
        media.write_video(
            video_path.as_posix(),
            frames,
            fps=1.0 / (eval_env.dt * render_every),
        )
        print(f"Saved fopg eval video to {video_path}")
        sys.exit(0)

    apg_params = locomotion_params.brax_apg_config(env_name)
    # Plumb the per-task episode cap into the trainer's EpisodeWrapper (the
    # env-config episode_length is not read by Go2SampleAPG itself), and make
    # eval report the deterministic policy instead of sampled actions.
    apg_params["episode_length"] = int(apg_env_cfg["episode_length"])
    apg_params["deterministic_eval"] = True
    print(apg_params)

    # apg_params["policy_updates"] = 1500
    # # apg_params["num_envs"] = 512
    # apg_params["deterministic_eval"] = False
    # apg_params["num_envs"] = 32
    # apg_params["num_eval_envs"] = 1
    # apg_params["horizon_length"] = 20

    # print(apg_params)

    with open(ckpt_path / "config.json", "w", encoding="utf-8") as fp:
        json.dump(apg_env_cfg.to_dict(), fp, indent=4)

    apg_training_params = dict(apg_params)
    training_params_for_json = dict(apg_training_params)
    if "network_factory" in training_params_for_json:
        del training_params_for_json["network_factory"]
    with open(ckpt_path / "training_params.json", "w", encoding="utf-8") as fp:
        json.dump(training_params_for_json, fp, indent=4)

    network_factory = apg_networks.make_apg_networks
    if "network_factory" in apg_params:
        del apg_training_params["network_factory"]
        network_factory = functools.partial(
            apg_networks.make_apg_networks, 
            **apg_params.network_factory)

    train_fn = functools.partial(
        apg.train, **dict(apg_training_params),
        network_factory=network_factory,
        randomization_fn=randomizer
        )

    wandb.init(project="sgps", name=exp_name, mode=_wandb_mode())

    from datetime import datetime
    x_data_apg = []
    y_data_apg = []
    ydataerr_apg = []
    times_apg = [datetime.now()]

    num_timesteps = apg_params["policy_updates"] * apg_params["horizon_length"] * apg_params["num_envs"] * apg_params["action_repeat"]
    updates_per_epoch = round(apg_params["policy_updates"] / max(apg_params["num_evals"] - 1, 1))
    scale_it = updates_per_epoch * apg_params["horizon_length"] * apg_params["num_envs"] * apg_params["action_repeat"]

    def progress_apg(num_steps, metrics):

        times_apg.append(datetime.now())
        x_data_apg.append(num_steps * scale_it)
        y_data_apg.append(metrics["eval/episode_reward"])
        ydataerr_apg.append(metrics["eval/episode_reward_std"])
        wandb.log(metrics,step=num_steps * scale_it)

    make_inference_fn, params, metrics = train_fn(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        progress_fn=progress_apg
    )

    wandb.finish()

    num_timesteps = apg_params["policy_updates"] * apg_params["horizon_length"] * apg_params["num_envs"] * apg_params["action_repeat"]
    model_path = (
        Path(MODEL_PATH_OVERRIDE)
        if MODEL_PATH_OVERRIDE is not None
        else ckpt_path / str(num_timesteps)
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_params(model_path.as_posix(), params)
    print(f"Saved APG policy params to {model_path}.")