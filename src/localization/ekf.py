"""Extended Kalman Filter: Encoder + IMU füzyonu."""
import numpy as np

from src.core.robot import RobotState
from src.core.utils import wrap_angle
from src.config import (
    DT, EKF_P0,
    ENCODER_SIGMA_V, ENCODER_SIGMA_OMEGA,
    IMU_SIGMA_THETA,
)


class EKF:
    """Genişletilmiş Kalman Filtresi: Encoder + IMU füzyonu.

    Durum:   [x, y, θ]
    Kontrol: [v_enc, ω_enc]
    Gözlem:  θ_IMU
    """

    def __init__(self, initial_state: RobotState):
        self.x = initial_state.as_array().astype(np.float64)  # (3,)
        self.P = EKF_P0.copy().astype(np.float64)             # (3,3)

        self.M = np.diag([
            ENCODER_SIGMA_V ** 2,
            ENCODER_SIGMA_OMEGA ** 2,
        ], ).astype(np.float64)                                # (2,2)
        self.R = float(IMU_SIGMA_THETA ** 2)                   # skalar
        self.H = np.array([[0.0, 0.0, 1.0]])                   # (1,3)

    # ------------------------------------------------------------------
    def predict(self, v: float, omega: float, dt: float = DT) -> None:
        """EKF predict adımı — hareket modeli + kovaryans yayılımı."""
        x, y, theta = self.x
        theta_mid = theta + omega * dt / 2.0
        cos_m = np.cos(theta_mid)
        sin_m = np.sin(theta_mid)

        # Durum tahmini (midpoint integration — Jacobian'lar burada hesaplı)
        self.x[0] = x + v * cos_m * dt
        self.x[1] = y + v * sin_m * dt
        self.x[2] = wrap_angle(theta + omega * dt)

        # Jacobian F (3×3): ∂f/∂x
        F = np.array([
            [1.0, 0.0, -v * sin_m * dt],
            [0.0, 1.0,  v * cos_m * dt],
            [0.0, 0.0,  1.0           ],
        ], dtype=np.float64)

        # Jacobian V (3×2): ∂f/∂u
        V = np.array([
            [cos_m * dt, -v * sin_m * dt ** 2 / 2.0],
            [sin_m * dt,  v * cos_m * dt ** 2 / 2.0],
            [0.0,         dt                        ],
        ], dtype=np.float64)

        # Proses gürültüsü (her adımda yenilenir)
        Q = V @ self.M @ V.T

        # Kovaryans yayılımı + simetri
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    # ------------------------------------------------------------------
    def update(self, z_theta: float) -> None:
        """EKF update adımı — IMU yönelim ölçümü."""
        # İnovasyon (⚠️ wrap_angle zorunlu)
        innovation = wrap_angle(z_theta - self.x[2])

        # İnovasyon kovaryansı (skalar)
        S = self.P[2, 2] + self.R

        # Kalman kazancı (3×1)
        K = self.P[:, 2:3] / S          # shape (3,1)

        # Durum güncellemesi + açı sarması
        self.x = self.x + K.flatten() * innovation
        self.x[2] = wrap_angle(self.x[2])

        # Kovaryans güncellemesi + simetri
        I = np.eye(3, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)

    # ------------------------------------------------------------------
    def step(self, v_enc: float, omega_enc: float, z_imu: float) -> RobotState:
        """Bir tam EKF adımı: predict → update → durum tahmini."""
        self.predict(v_enc, omega_enc)
        self.update(z_imu)
        return RobotState.from_array(self.x)

    def get_state(self) -> RobotState:
        return RobotState.from_array(self.x)

    def get_covariance(self) -> np.ndarray:
        return self.P.copy()
