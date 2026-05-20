"""Tekerlek encoder simülatörü — (v, ω) ölçer."""
import numpy as np
from typing import Tuple

from src.config import ENCODER_SIGMA_V, ENCODER_SIGMA_OMEGA


class Encoder:
    """Tekerlek encoder simülatörü — (v, ω) ölçer."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def measure(self, v_true: float, omega_true: float) -> Tuple[float, float]:
        """Doğrusal ve açısal hız ölçümü.

        Args:
            v_true:     Gerçek doğrusal hız (robotun uyguladığı komut) [m/s]
            omega_true: Gerçek açısal hız [rad/s]

        Returns:
            (v_measured, omega_measured)
        """
        v_meas = v_true + self.rng.normal(0, ENCODER_SIGMA_V)
        omega_meas = omega_true + self.rng.normal(0, ENCODER_SIGMA_OMEGA)
        return v_meas, omega_meas
