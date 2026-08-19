"""On-the-fly humanoid gait reference generation for G1SampleAPG.

The H1 generator (which carries the validated posture-stiff reward
recipe and the body-frame ang-vel fix) with G1 morphology numbers. Foot
site names are identical, so only the gait timing and heights change:
G1's legs are ~25% shorter than H1's (pelvis 0.785 vs 0.98), so the jog
starting point rescales to [duty 0.3, cadence 1.7 Hz, amplitude 0.10 m]
at vx 0.8 — stage-1 generation arms tune from there.
"""

import jax.numpy as jp
import numpy as np
from ml_collections import config_dict

from sgps.envs import h1_online_ref


def default_gen_config() -> config_dict.ConfigDict:
    cfg = h1_online_ref.default_gen_config()
    cfg.default_vx = 0.8
    cfg.base_height = 0.785  # pelvis height of the G1 home keyframe
    # G1's foot site sits at the ankle-roll origin, 0.037 m above the
    # foot-box sole — offset the gait-target envelope accordingly
    # (arm-a1 post-mortem: a ground-level baseline demands feet pressed
    # 3.7 cm into the floor at stance).
    cfg.foot_z0 = 0.037
    # H1's jog table entry is its plant's timing; G1 starts from the
    # leg-length-rescaled values (overridable per arm via gait_params).
    cfg.gait_params = [0.3, 1.7, 0.10]
    return cfg


class G1OnlineReferenceGenerator(h1_online_ref.H1OnlineReferenceGenerator):
    _FEET_SITE_NAMES = ("left_foot", "right_foot")

    def _rest_action(self):
        # The action that HOLDS THE HOME POSE: G1's anchor sits at the
        # restricted-range midpoints, so a zero rest action commands a
        # deep knee crouch (0.785 vs home 0.3) — the a1 arm visibly
        # squatted at plan resets and drifted backward fighting it.
        return jp.clip(
            (self._default_pose - jp.asarray(self._action_loc))
            / jp.asarray(self._action_scale),
            -1.0,
            1.0,
        )


# Uniform module interface for the runner's robot dispatch.
OnlineReferenceGenerator = G1OnlineReferenceGenerator


def validate_reference(qpos: np.ndarray, qvel: np.ndarray, dt: float) -> dict:
    """G1 sanity gates on a generated reference; raises on failure."""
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
    if stats["base_z_min"] < 0.45:
        problems.append(
            f"pelvis too low ({stats['base_z_min']:.3f} m) — likely fell"
        )
    if stats["max_abs_roll"] > 0.7 or stats["max_abs_pitch"] > 0.7:
        problems.append("base rolled/pitched > 0.7 rad — likely unstable")
    if not 0.3 < stats["mean_vx"] < 2.0:
        problems.append(
            f"mean forward velocity {stats['mean_vx']:.2f} m/s outside "
            "[0.3, 2.0]"
        )
    if problems:
        raise RuntimeError(
            "Generated G1 reference failed validation: "
            + "; ".join(problems)
            + f" (stats: {stats})"
        )
    return stats
