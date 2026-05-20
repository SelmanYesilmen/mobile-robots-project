"""Non-holonomic diferansiyel robot kinematik modeli."""
from dataclasses import dataclass

import numpy as np

from src.core.utils import wrap_angle
from src.config import DT


@dataclass
class RobotState:
    """Robot durumu: (x, y, θ).

    Attributes:
        x: Dünya koordinatı x [m]
        y: Dünya koordinatı y [m]
        theta: Yönelim [rad], [-π, π] aralığında
    """
    x: float
    y: float
    theta: float

    def as_array(self) -> np.ndarray:
        """Durumu 3 elemanlı NumPy dizisi olarak döndür."""
        return np.array([self.x, self.y, self.theta])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'RobotState':
        """3 elemanlı diziden durum oluştur."""
        return cls(x=float(arr[0]), y=float(arr[1]), theta=float(arr[2]))


class Robot:
    """Non-holonomic (diferansiyel) mobil robot kinematik modeli.

    Hem ground truth simülasyon hem de localization için aynı sınıf kullanılır.
    """

    def __init__(self, initial_state: RobotState):
        self.state = initial_state

    def step(self, v: float, omega: float, dt: float = DT) -> RobotState:
        """Robot durumunu midpoint integration ile ilerlet.

        Args:
            v: Doğrusal hız [m/s]
            omega: Açısal hız [rad/s]
            dt: Zaman adımı [s]

        Returns:
            Yeni durum (aynı zamanda self.state güncellenir).
        """
        self.state = Robot.predict(self.state, v, omega, dt)
        return self.state

    @staticmethod
    def predict(state: RobotState, v: float, omega: float, dt: float = DT) -> RobotState:
        """Saf fonksiyon: durumu değiştirmeden bir sonraki durumu tahmin et.

        EKF predict adımında kullanılır.

        Midpoint integration:
            theta_mid = theta + omega * dt / 2
            x_new     = x + v * cos(theta_mid) * dt
            y_new     = y + v * sin(theta_mid) * dt
            theta_new = wrap(theta + omega * dt)
        """
        theta_mid = state.theta + omega * dt / 2.0
        x_new = state.x + v * np.cos(theta_mid) * dt
        y_new = state.y + v * np.sin(theta_mid) * dt
        theta_new = wrap_angle(state.theta + omega * dt)
        return RobotState(x=x_new, y=y_new, theta=theta_new)
