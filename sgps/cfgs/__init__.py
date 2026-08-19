"""Per-task training configs (YAML, one file per task).

The task name IS the filename: SGPS_TASK=trot_online loads
sgps/cfgs/trot_online.yaml. Adding a task (e.g. a new gait) = dropping a
new .yaml here — no registration step. sgps/scripts/runner.py loads the
config and applies it to training and evaluation.

Schema:

  reference_path      npz with the kinematic reference, or null for online
                      generation at trainer startup
  reference_loop      whether the env wraps the reference cyclically
  max_episode_length  per-episode step cap (clipped to the reference length)
  reference_video     filename for the reference-validation video
  online_reference    generate the reference with the DIAL sampler at
                      startup (optional, default false)
  gen_overrides       overrides on go2_online_ref.default_gen_config() for
                      online generation — gait name, default_vx, num_steps,
                      sampler settings (optional; gait names come from
                      go2_sampling._GAIT_PHASES: stand/walk/trot/canter/
                      gallop)
  env_overrides       dotted-path overrides on the Go2SampleAPG config
                      (Kp/Kd, terrain, reward scales, RSI window, ...)
  fopg_overrides      overrides on params.fopg_config — the task's
                      known-good trainer recipe (optional;
                      SGPS_FOPG_OVERRIDES still wins for ad-hoc sweeps)
"""

from pathlib import Path

import yaml

_CFG_DIR = Path(__file__).parent

_REQUIRED = (
    "reference_loop",
    "max_episode_length",
    "reference_video",
    "env_overrides",
)
_OPTIONAL_DEFAULTS = {
    "reference_path": None,
    "online_reference": False,
    "gen_overrides": {},
    "fopg_overrides": {},
}


def available_tasks() -> list:
    return sorted(p.stem for p in _CFG_DIR.glob("*.yaml"))


def get_task_config(name: str) -> dict:
    path = _CFG_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(
            f"Unknown task '{name}' (no {path.name} in sgps/cfgs). "
            f"Available: {available_tasks()}"
        )
    with open(path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    missing = [k for k in _REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f"{path.name} is missing required keys: {missing}")
    for key, default in _OPTIONAL_DEFAULTS.items():
        if cfg.get(key) is None:
            cfg[key] = default
    return cfg
