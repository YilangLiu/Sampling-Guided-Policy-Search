"""Unitree H1 humanoid reference-imitation environment.

A thin morphology subclass of Go2SampleAPG: the tracking machinery
(reference loading/ensembles, RSI + noise, deviation/height termination,
reward kernels, perturbations) is index-generic given the class hooks —
only the scene map, foot geoms, root body, and PD/action constants
differ. The plant mirrors the Go2 recipe: position-servo actuators driven
as ctrl = home + clip(a, -1, 1) * action_scale, with dial-mpc's per-joint
PD gains (kp 200 legs/torso, 60 ankles/arms; kd 5 / 1.5) instead of the
Go2's scalar Kp/Kd.

Observation (74-D): g_local 3 + (qpos[7:26]-home) 19 + last_action 19 +
kin_ref 19 + base_pos_err_local 3 + base_linvel_local 3 +
ref_base_linvel_local 3 + base_angvel_local 3 + phase 2.

action_scale = dial-mpc's per-joint SAMPLING half-ranges (its
UnitreeH1WalkEnv.joint_range), so the policy plans in the same joint
envelope the DIAL H1 tasks sample in.
"""

from typing import Any, Dict, Optional, Union

import jax.numpy as jp
import numpy as np
from ml_collections import config_dict

from sgps.envs import constants as consts
from sgps.envs import go2_sample_apg
from sgps.envs.base import Go2Env

# dial-mpc UnitreeH1WalkEnvConfig PD gains, in actuator order:
# left leg (hip yaw/roll/pitch, knee, ankle), right leg, torso,
# left arm (shoulder pitch/roll/yaw, elbow), right arm.
H1_KP = [
    200.0, 200.0, 200.0, 200.0, 60.0,
    200.0, 200.0, 200.0, 200.0, 60.0,
    200.0,
    60.0, 60.0, 60.0, 60.0,
    60.0, 60.0, 60.0, 60.0,
]
H1_KD = [
    5.0, 5.0, 5.0, 5.0, 1.5,
    5.0, 5.0, 5.0, 5.0, 1.5,
    5.0,
    1.5, 1.5, 1.5, 1.5,
    1.5, 1.5, 1.5, 1.5,
]
# dial-mpc's act2joint maps action 0 to the MIDPOINT of its H1 joint
# sampling table (UnitreeH1WalkEnv.joint_range) and +-1 to its ends —
# NOT to the home pose. Match it exactly: loc = range midpoints, scale =
# half-spans. (A home-centered mapping shifts the hip-pitch envelope to
# [-1.4, 0.6] and the ankle to [-0.9, 0.1]: too little hip flexion and
# dorsiflexion to swing the leg forward at speed — both no-vx-arm
# references fell exactly that way.)
H1_ACTION_LOC = (
    [0.0, 0.0, 0.0, 0.87, -0.1] * 2
    + [0.0]
    + [0.0, 0.0, 0.0, 0.0] * 2
)
H1_ACTION_SCALE = (
    [0.3, 0.3, 1.0, 0.87, 0.5] * 2
    + [0.5]
    + [0.78, 0.3, 0.3, 0.3] * 2
)


def default_config() -> config_dict.ConfigDict:
    cfg = go2_sample_apg.default_config()
    with cfg.ignore_type():
        cfg.Kp = list(H1_KP)
        cfg.Kd = list(H1_KD)
    cfg.env.action_scale = list(H1_ACTION_SCALE)
    # 5 substeps at ctrl_dt 0.02: the H1 plant has only two foot-capsule
    # collision pairs, and dial-mpc ran this model at a bare 0.02 s
    # timestep — 0.004 s is comfortably finer while staying 2x cheaper
    # than the Go2 default.
    cfg.sim_dt = 0.004
    return cfg


class H1SampleAPG(go2_sample_apg.Go2SampleAPG):
    """H1 sampled-reference imitation environment for APG/FoPG training."""

    _FEET_GEOM_NAMES = tuple(consts.H1_FEET_GEOMS)
    _ROOT_BODY_NAME = consts.H1_ROOT_BODY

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
                "flat": consts.H1_FLAT_XML,
            }[terrain]
        except KeyError as e:
            raise ValueError(
                f"Unknown env.terrain={terrain!r} for H1; expected 'flat'"
            ) from e
        Go2Env.__init__(
            self,
            xml_path=xml_path.as_posix(),
            config=config,
            config_overrides=config_overrides,
        )
        self._terrain = terrain
        self._post_init()
        # dial-faithful action anchor (see H1_ACTION_LOC): _post_init sets
        # loc = home pose (the Go2 convention); H1 anchors at the sampling
        # range midpoints instead.
        self.action_loc = jp.array(H1_ACTION_LOC, dtype=self._dtype)
        # The tracking machinery indexes the root as body 1 (xquat[1],
        # xpos[1], cvel[1]) — true for both vendored plants, but cheap to
        # guarantee against future scene edits.
        assert self.base_id == 1, (
            f"{self._ROOT_BODY_NAME} must be body 1, got {self.base_id}"
        )

    def _make_cosine_reference(self) -> None:
        # Reference-free construction placeholder (the online generator
        # builds the env before any reference exists; Go2's cosine leg
        # wave is quadruped-specific): a constant home-pose reference.
        self.l_cycle = 200
        ref_qpos = np.tile(np.asarray(self._init_q)[None], (self.l_cycle, 1))
        ref_qvel = np.zeros((self.l_cycle, self.mjx_model.nv))
        self.kinematic_ref_qpos = jp.array(ref_qpos, dtype=self._dtype)
        self.kinematic_ref_qvel = jp.array(ref_qvel, dtype=self._dtype)
        self.num_refs = 1
        self._ref_qpos = self.kinematic_ref_qpos[None]
        self._ref_qvel = self.kinematic_ref_qvel[None]
