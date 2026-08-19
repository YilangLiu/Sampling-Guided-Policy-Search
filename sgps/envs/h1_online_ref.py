"""On-the-fly humanoid gait reference generation for H1SampleAPG.

The Go2 online generator (go2_online_ref.OnlineReferenceGenerator) with
the H1 morphology hooks: two foot sites and dial-mpc's H1 gait tables
(UnitreeH1WalkEnv._gait_phase/_gait_params — both feet half a cycle
apart; "jog" is the 2 Hz flight-phase gait behind the unitree_h1_jog
demo and is what this project calls the humanoid trot). Everything else
— the node-diffusion sampler, planning in the training policy's own
position-servo action space, recorded expert actions as BC targets — is
inherited unchanged.

Defaults mirror dial-mpc's unitree_h1_jog example where the plants
agree (Hsample 25, Ndiffuse 4, horizon_diffuse_factor 1.0, ramp 3 s)
and this project's position-PD experience where they don't: vx starts
at 1.0 m/s rather than the torque plant's 2.0 (the online-ref gait
tables note: the PD plant cannot track every torque-plant timing —
retune via gen_overrides, keeping the phase structure).
"""

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from typing import Dict

from sgps.envs import go2_online_ref

_H1_GAIT_PHASES: Dict[str, jax.Array] = {
    "stand": jp.zeros(2),
    "slow_walk": jp.array([0.0, 0.5]),
    "walk": jp.array([0.0, 0.5]),
    "jog": jp.array([0.0, 0.5]),
}
# [duty_ratio, cadence_hz, amplitude_m] — dial-mpc UnitreeH1WalkEnv values.
_H1_GAIT_PARAMS: Dict[str, jax.Array] = {
    "stand": jp.array([1.0, 1.0, 0.0]),
    "slow_walk": jp.array([0.6, 0.8, 0.15]),
    "walk": jp.array([0.5, 1.0, 0.15]),
    "jog": jp.array([0.3, 2.0, 0.2]),
}


def default_gen_config() -> config_dict.ConfigDict:
    """The VALIDATED humanoid-jog recipe (references/h1_trot_online_1000f
    = arm A2, 2026-08-05): posture-stiff weights + dial's full action
    envelope + a cadence retuned for the position-PD plant. Ledger of
    what failed on the way (all with the corrected midpoint action
    anchor): dial-mpc's own H1 weights (gaits 0.0125-equivalent, height
    0.5 @ 1.3, upright 0.5) let the robot pitch over by t=3 s even at
    walk — too lax for this stiffer servo plant; a 0.6x-shrunk action
    envelope removed the recovery authority and fell where 1.0 stood;
    upright 1.5 at N=2048 flipped the jog (running needs lean) yet
    PASSES at N=4096 with margin (max pitch 0.40, footfall exactly on
    the 1.5 Hz command) — the bigger population finds upright gaits the
    small one cannot.
    """
    cfg = go2_online_ref.default_gen_config()
    cfg.gait = "jog"
    cfg.default_vx = 1.0
    cfg.ramp_up_time = 3.0
    cfg.base_height = 0.98  # pelvis height of the home keyframe
    cfg.hsample = 25
    cfg.num_diffuse = 4
    cfg.horizon_diffuse_factor = 1.0
    cfg.num_samples = 4096
    cfg.reward_scales.gaits = 0.1
    cfg.reward_scales.upright = 1.5
    cfg.reward_scales.yaw = 0.3
    cfg.reward_scales.vel = 1.0
    cfg.reward_scales.ang_vel = 1.0
    cfg.reward_scales.height = 1.0
    return cfg


class H1OnlineReferenceGenerator(go2_online_ref.OnlineReferenceGenerator):
    _FEET_SITE_NAMES = ("left_foot", "right_foot")
    _GAIT_PHASES = _H1_GAIT_PHASES
    _GAIT_PARAMS = _H1_GAIT_PARAMS

    def _body_ang_vel(self, data, quat):
        # MuJoCo free-joint angular velocity is already body-frame; the
        # parent's rotate_inv is only a no-op under the flat-gait pure-yaw
        # assumption, which a jogging humanoid's pitch/roll violates.
        return data.qvel[3:6]


# Uniform module interface for the runner's robot dispatch.
OnlineReferenceGenerator = H1OnlineReferenceGenerator


def validate_reference(qpos: np.ndarray, qvel: np.ndarray, dt: float) -> dict:
    """H1 sanity gates on a generated reference; raises on failure."""
    base_z = qpos[:, 2]
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    duration = (qpos.shape[0] - 1) * dt
    stats = {
        "frames": int(qpos.shape[0]),
        "duration_s": float(duration),
        "mean_vx": float((qpos[-1, 0] - qpos[0, 0]) / duration),
        "net_dy": float(qpos[-1, 1] - qpos[0, 1]),
        "base_z_min": float(base_z.min()),
        "base_z_max": float(base_z.max()),
        "max_abs_roll": float(np.abs(roll).max()),
        "max_abs_pitch": float(np.abs(pitch).max()),
        "max_joint_vel": float(np.abs(qvel[:, 6:]).max()),
    }
    problems = []
    if stats["base_z_min"] < 0.60:
        problems.append(
            f"pelvis too low ({stats['base_z_min']:.3f} m) — likely fell"
        )
    if stats["max_abs_roll"] > 0.7 or stats["max_abs_pitch"] > 0.7:
        problems.append("base rolled/pitched > 0.7 rad — likely unstable")
    if not 0.4 < stats["mean_vx"] < 2.6:
        problems.append(
            f"mean forward velocity {stats['mean_vx']:.2f} m/s outside "
            "[0.4, 2.6]"
        )
    if problems:
        raise RuntimeError(
            "Generated H1 reference failed validation: "
            + "; ".join(problems)
            + f" (stats: {stats})"
        )
    return stats
