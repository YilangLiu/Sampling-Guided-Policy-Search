from typing import Any, Dict, Optional, Union

from etils import epath
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx

from mujoco_playground._src import mjx_env
from sgps.envs import constants as consts

def get_assets() -> Dict[str, bytes]:
  # All robot/scene XMLs and meshes are vendored in the package; no
  # menagerie fetch. Includes and mesh files resolve by filename through
  # this dict (models are loaded with from_xml_path(..., assets=...)).
  assets = {}
  mjx_env.update_assets(assets, consts.ROOT_PATH / "xmls", "*.xml")
  mjx_env.update_assets(assets, consts.ROOT_PATH / "xmls" / "assets")
  return assets

class Go2Env(mjx_env.MjxEnv):
    """Base class for Go2 environments."""

    def __init__(
        self,
        xml_path: str,
        config: config_dict.ConfigDict,
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ) -> None:
        super().__init__(config, config_overrides)
        self._xml_path = xml_path
        self._mj_model = mujoco.MjModel.from_xml_path(self._xml_path, assets=get_assets())
        self._mj_model.opt.timestep = config.sim_dt
        # self._mj_model.opt.impratio = config.env.impratio
        # Modify PD gains (scalar, or one entry per joint/actuator — the H1
        # plant carries dial-mpc's per-joint gains in its task config).
        # None = keep the XML's own actuator gains / joint damping (the G1
        # plant ships DeepMind-tuned per-class servo gains in its XML).
        import numpy as _np
        if config.Kd is not None:
            self._mj_model.dof_damping[6:] = _np.asarray(config.Kd)
        if config.Kp is not None:
            self._mj_model.actuator_gainprm[:, 0] = _np.asarray(config.Kp)
            self._mj_model.actuator_biasprm[:, 1] = -_np.asarray(config.Kp)

        self._mj_model.vis.global_.offwidth = 3840
        self._mj_model.vis.global_.offheight = 2160

        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        self._imu_site_id = self._mj_model.site("imu").id

    def get_upvector(self, data: mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(
            self.mj_model, data, consts.UPVECTOR_SENSOR
        )

    def get_gravity(self, data: mjx.Data) -> jax.Array:
        return data.site_xmat[self._imu_site_id].T @ jp.array([0, 0, -1])

    def get_global_linvel(self, data: mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(
            self.mj_model, data, consts.GLOBAL_LINVEL_SENSOR
        )

    def get_global_angvel(self, data: mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(
            self.mj_model, data, consts.GLOBAL_ANGVEL_SENSOR
        )

    def get_local_linvel(self, data: mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(
            self.mj_model, data, consts.LOCAL_LINVEL_SENSOR
        )

    def get_accelerometer(self, data: mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(
            self.mj_model, data, consts.ACCELEROMETER_SENSOR
        )

    def get_gyro(self, data: mjx.Data) -> jax.Array:
        return mjx_env.get_sensor_data(
            self.mj_model, data, consts.GYRO_SENSOR
        )

    def get_feet_pos(self, data: mjx.Data) -> jax.Array:
        return jp.vstack([
            mjx_env.get_sensor_data(self.mj_model, data, sensor_name)
            for sensor_name in consts.FEET_POS_SENSOR
        ])

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return self._mjx_model.nu

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model
    
