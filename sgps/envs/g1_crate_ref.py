"""On-the-fly push-crate reference generation for the G1.

dial-mpc's unitree_h1_push_crate design ported onto the G1 generator:
the robot's velocity target forces forward progress, the crate is in
the way, and a contact term shapes HOW it pushes (+1 per
hand-on-crate-face contact below the push band, -1 per
torso/thigh/shin/foot-on-crate contact — dial's structure with
geom-mask indexing instead of its hardcoded contact-table indices).
The crate is a single slide DoF, so the generated reference records
its trajectory alongside the robot and the tracking stages demand the
push be reproduced.

Two G1-specific additions beyond dial (rationale in
results/ADOPTED.md): the episode is CONTACT-START — the crate-scene
home keyframe holds the hands 2 cm off the face, because the
walk-up-and-engage transition exceeds the sampler horizon — and the
reward carries a crate_vel schedule term, because dial's friction-50
crate cannot run away while ours can: without a price on crate speed,
shoving the crate clear and walking behind it is reward-optimal.

The defaults below are the adopted-generation config: a quasi-static
creep-push on the stock 18 kg crate (calm high-duty shuffle, vx at
the force-feasible steady-push speed, Hsample 40 for stance stability
under push pressure, ang_vel damping against sagittal rocking).
"""

import jax.numpy as jp
import numpy as np
from ml_collections import config_dict

from sgps.envs import g1_online_ref


def default_gen_config() -> config_dict.ConfigDict:
    cfg = g1_online_ref.default_gen_config()
    cfg.num_steps = 500
    cfg.gait = "slow_walk"
    # Calm shuffle: high duty, slow cadence, low amplitude — stepping
    # pumps the sagittal oscillation that ends push episodes.
    cfg.gait_params = [0.7, 0.7, 0.04]
    # Force-feasible steady-push speed on the stock crate: the push
    # force must beat 25 N of slide friction, and a leaning robot only
    # transfers ~30 N per 5 degrees before the lean itself destabilizes.
    cfg.default_vx = 0.08
    cfg.ramp_up_time = 10.0
    # Obstacle-task convention (go2_online_ref gait-tables note): under
    # body-frame tracking the sampler can yaw away from the obstacle and
    # satisfy the command moving parallel to it.
    cfg.vel_frame = "world"
    # 0.8 s horizon: the walk recipes' 0.5 s cannot see far enough past
    # a push-pressure disturbance to plan the recovery.
    cfg.hsample = 40
    # Lean-tolerant but not floppy (dial used 0.01, fall-prone here).
    cfg.reward_scales.upright = 1.2
    cfg.reward_scales.vel = 2.0
    # Damp sagittal rocking: the lean-on-crate equilibrium oscillates in
    # pitch with a period longer than the sampling horizon.
    cfg.reward_scales.ang_vel = 2.0
    cfg.reward_scales.crate_contact = 0.15
    # Crate-velocity tracking: dial's reward has no crate term because
    # its friction-50 crate cannot run away; ours can, and shoving the
    # crate clear then walking behind it is otherwise reward-optimal.
    # Pricing the crate's own speed against the command punishes both
    # the shove and the stand-and-touch creep.
    cfg.reward_scales.crate_vel = 3.0
    return cfg


class G1PushCrateGenerator(g1_online_ref.G1OnlineReferenceGenerator):
    _WANTED_GEOMS = ("left_hand_collision", "right_hand_collision")
    _UNWANTED_GEOMS = (
        "torso_collision", "left_thigh", "right_thigh",
        "left_shin", "right_shin", "left_foot", "right_foot",
    )
    # Hands must push the face, not the top edge (dial's z < 1.1 analogue;
    # the contact-start pose grazes the face at z 0.85, top at 0.90).
    _PUSH_BAND_Z = 0.88

    def __init__(self, env, cfg: config_dict.ConfigDict = None):
        super().__init__(env, cfg)
        mm = env.mj_model
        self._crate_gid = int(mm.geom("crate").id)
        self._wanted_gids = jp.array(
            [mm.geom(n).id for n in self._WANTED_GEOMS], dtype=jp.int32
        )
        self._unwanted_gids = jp.array(
            [mm.geom(n).id for n in self._UNWANTED_GEOMS], dtype=jp.int32
        )
        self._crate_qadr = int(mm.joint("crate_slide").qposadr[0])
        self._crate_dadr = int(mm.joint("crate_slide").dofadr[0])

    def _task_reward(self, data, t):
        r = super()._task_reward(data, t)
        c = data._impl.contact
        touching = c.dist < 1e-3
        is_crate = (c.geom == self._crate_gid).any(-1)
        other = jp.where(
            c.geom[:, 0] == self._crate_gid, c.geom[:, 1], c.geom[:, 0]
        )
        hand = (
            is_crate
            & jp.isin(other, self._wanted_gids)
            & (c.pos[:, 2] < self._PUSH_BAND_Z)
        )
        bad = is_crate & jp.isin(other, self._unwanted_gids)
        crate_contact = (
            jp.sum(hand & touching) - jp.sum(bad & touching)
        ).astype(r.dtype)
        r = r + self.cfg.reward_scales.crate_contact * crate_contact
        if float(self.cfg.reward_scales.get("crate_vel", 0.0)) > 0.0:
            ramp = jp.minimum(t / self.cfg.ramp_up_time, 1.0)
            crate_v = data.qvel[self._crate_dadr]
            r = r - self.cfg.reward_scales.crate_vel * jp.square(
                crate_v - self.cfg.default_vx * ramp
            )
        return r


# Contact-start action anchor for the crate task: arms hold the push
# pose (== the crate scene's home keyframe arms, so the rest action is
# ~zero there); legs/waist keep the validated trot midpoint anchor.
G1_PUSH_ACTION_LOC = (
    [0.0, 0.0, 0.0, 0.785, 0.0, 0.0] * 2
    + [0.0, 0.0, 0.0]
    + [-0.6, 0.2, 0.0, 0.9, 0.0, 0.0, 0.0]
    + [-0.6, -0.2, 0.0, 0.9, 0.0, 0.0, 0.0]
)

OnlineReferenceGenerator = G1PushCrateGenerator


def validate_reference(qpos: np.ndarray, qvel: np.ndarray, dt: float) -> dict:
    """Push-crate gates: the G1 robot gates (wider/lower vx band — the
    robot moves at crate-push speed) + the crate must actually move."""
    base_z = qpos[:, 2]
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    duration = (qpos.shape[0] - 1) * dt
    crate_dx = float(qpos[-1, -1] - qpos[0, -1])
    stats = {
        "frames": int(qpos.shape[0]),
        "duration_s": float(duration),
        "mean_vx": float((qpos[-1, 0] - qpos[0, 0]) / duration),
        "net_dy": float(qpos[-1, 1] - qpos[0, 1]),
        "base_z_min": float(base_z.min()),
        "max_abs_roll": float(np.abs(roll).max()),
        "max_abs_pitch": float(np.abs(pitch).max()),
        "crate_dx": crate_dx,
    }
    problems = []
    if stats["base_z_min"] < 0.45:
        problems.append(
            f"pelvis too low ({stats['base_z_min']:.3f} m) — likely fell"
        )
    if stats["max_abs_roll"] > 0.7:
        problems.append("base rolled > 0.7 rad — likely unstable")
    if stats["max_abs_pitch"] > 0.9:
        # Pushing leans further forward than jogging; the fall catcher is
        # the pelvis-height gate above.
        problems.append("base pitched > 0.9 rad — likely unstable")
    if not 0.03 < stats["mean_vx"] < 1.2:
        # The stock crate's slide friction force-limits steady progress
        # to ~0.06-0.08 m/s — the lower bound only catches "not moving".
        problems.append(
            f"mean forward velocity {stats['mean_vx']:.2f} m/s outside "
            "[0.03, 1.2]"
        )
    if crate_dx < 0.35:
        problems.append(
            f"crate pushed only {crate_dx:.2f} m (< 0.35 m) — not a push"
        )
    if problems:
        raise RuntimeError(
            "Generated G1 push-crate reference failed validation: "
            + "; ".join(problems)
            + f" (stats: {stats})"
        )
    return stats
