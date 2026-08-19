"""Unitree G1 humanoid reference-imitation environment.

Sibling of H1SampleAPG on the playground-vendored 29-DoF G1
(g1_restricted.xml: restricted locomotion joint ranges, feet-only box
collisions, DeepMind-tuned per-class position-servo gains carried in the
XML — Kp/Kd are None here so the base env keeps them).

Observation (104-D): g_local 3 + (qpos[7:36]-home) 29 + last_action 29 +
kin_ref 29 + base_pos_err_local 3 + base_linvel_local 3 +
ref_base_linvel_local 3 + base_angvel_local 3 + phase 2.

Action envelope (the H1 campaign's central lesson — width trades
stability against recovery authority, and a curated envelope beats a
derived one): legs + waist anchor at the RESTRICTED joint-range
midpoints with full half-spans (the ranges playground curated for
locomotion), except the unrestricted waist yaw (+-2.62) and the waist
roll/pitch, capped at 0.3/0.25/0.25 — a jog barely uses waist. Arms
anchor at the home pose with small scales (jog arm carriage, not
manipulation); wrists near-frozen at 0.1.
"""

from typing import Any, Dict, Optional, Union

import jax.numpy as jp
from ml_collections import config_dict

from sgps.envs import constants as consts
from sgps.envs import go2_sample_apg
from sgps.envs import h1_sample_apg
from sgps.envs.base import Go2Env

# Actuator order: L leg (hip P/R/Y, knee, ankle P/R), R leg, waist (Y/R/P),
# L arm (shoulder P/R/Y, elbow, wrist R/P/Y), R arm.
G1_ACTION_LOC = (
    [0.0, 0.0, 0.0, 0.785, 0.0, 0.0] * 2
    + [0.0, 0.0, 0.0]
    + [0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0]
    + [0.2, -0.2, 0.0, 1.28, 0.0, 0.0, 0.0]
)
# Round-4 post-mortem (both jog AND the walk control fell upright-then-
# over with stiff ankles): the action scale doubles as the sampler's
# per-node exploration std, and the full restricted half-spans made the
# sample population laterally violent (hip roll/yaw sigma 0.5/0.7 vs the
# working H1 envelope's 0.3/0.3) on a much narrower-stance biped. Tame
# the LATERAL/ROTATIONAL axes to H1-like widths and nearly lock the
# waist, keeping full sagittal authority (hip pitch 1.0, knee 0.785).
G1_ACTION_SCALE = (
    [1.0, 0.3, 0.3, 0.785, 0.4, 0.2] * 2
    + [0.15, 0.1, 0.1]
    + [0.4, 0.3, 0.3, 0.4, 0.1, 0.1, 0.1] * 2
)


# The XML's servo gains with STIFFENED ANKLES (pitch 20 -> 60, roll
# 2 -> 20; wrists stay near-passive at 2). playground's near-free
# ankles suit its long-horizon RL; the 0.5 s sampling horizon needs an
# ankle strategy — with kp-2 roll the stage-1 arms balanced ~2-5 s then
# fell (backward drift round 2, forward lunge round 3) at every gait
# timing tried. dial-mpc's H1 runs kp 60 ankles for exactly this reason.
G1_KP = (
    [75.0, 75.0, 75.0, 75.0, 60.0, 20.0] * 2
    + [75.0, 75.0, 75.0]
    + [75.0, 75.0, 75.0, 75.0, 2.0, 2.0, 2.0] * 2
)


def default_config() -> config_dict.ConfigDict:
    cfg = go2_sample_apg.default_config()
    with cfg.ignore_type():
        # Per-joint gains (XML values + ankle stiffening above); joint
        # damping stays the XML's per-class values.
        cfg.Kp = list(G1_KP)
        cfg.Kd = None
    cfg.env.action_scale = list(G1_ACTION_SCALE)
    cfg.env.action_loc_override = []
    # The plant's NATIVE timestep. playground tuned this model at 0.002
    # with iterations=3; we run iterations=1 (BPTT), and at 0.004 the
    # box-feet condim-3 contacts diverge to NaN within a few hundred
    # sampler steps — iterations=1 + ls 5 + 0.002 is the Go2-proven combo.
    cfg.sim_dt = 0.002
    return cfg


class G1SampleAPG(h1_sample_apg.H1SampleAPG):
    """G1 sampled-reference imitation environment for APG/FoPG training."""

    _FEET_GEOM_NAMES = tuple(consts.G1_FEET_GEOMS)
    _ROOT_BODY_NAME = consts.G1_ROOT_BODY

    def __init__(
        self,
        task: str = None,
        config: config_dict.ConfigDict = None,
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        del task
        if config is None:
            config = default_config()
        terrain = config.env.get("terrain", "flat")
        if config_overrides and "env.terrain" in config_overrides:
            terrain = config_overrides["env.terrain"]
        try:
            xml_path = {
                "flat": consts.G1_FLAT_XML,
                "crate": consts.G1_CRATE_XML,
            }[terrain]
        except KeyError as e:
            raise ValueError(
                f"Unknown env.terrain={terrain!r} for G1; expected 'flat' "
                "or 'crate'"
            ) from e
        Go2Env.__init__(
            self,
            xml_path=xml_path.as_posix(),
            config=config,
            config_overrides=config_overrides,
        )
        self._terrain = terrain
        self._post_init()
        self.action_loc = jp.array(G1_ACTION_LOC, dtype=self._dtype)
        # Task-specific action anchor (e.g. a push-ready arm posture for
        # the crate task) — a full nu-length list in the task yaml.
        _loc_override = list(
            getattr(self._config.env, "action_loc_override", []) or []
        )
        if _loc_override:
            assert len(_loc_override) == self.mjx_model.nu
            self.action_loc = jp.array(_loc_override, dtype=self._dtype)
        assert self.base_id == 1, (
            f"{self._ROOT_BODY_NAME} must be body 1, got {self.base_id}"
        )
