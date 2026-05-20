"""IMU sensör simülatörü — yönelim (θ) ölçer."""
import numpy as np

from src.core.robot import RobotState
from src.core.utils import wrap_angle
from src.config import IMU_SIGMA_THETA


class IMU:
    """IMU sensör simülatörü — yönelim (θ) ölçer."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def measure(self, robot_pose: RobotState) -> float:
        """Yönelim ölçümü döndür.

        Args:
            robot_pose: Ground truth robot pozu

        Returns:
            Gürültülü θ ölçümü, [-π, π] aralığında.
        """
        z = robot_pose.theta + self.rng.normal(0, IMU_SIGMA_THETA)
        return wrap_angle(z)
