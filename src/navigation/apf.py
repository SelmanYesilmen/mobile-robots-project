"""Artificial Potential Field navigatörü. Spec §9.1."""
import numpy as np
from typing import Tuple

from src.core.robot import RobotState
from src.core.utils import wrap_angle
from src.sensors.lidar import LidarScan
from src.config import (
    APF_K_ATT, APF_K_REP, APF_D_0, APF_D_GOAL_STAR,
    APF_K_OMEGA, APF_F_REF,
    V_MAX, OMEGA_MAX, GOAL_TOLERANCE,
    APF_STUCK_THRESHOLD, APF_F_MIN, APF_F_KICK,
)


class APFNavigator:
    """Artificial Potential Field tabanlı reaktif navigatör.

    Yerel minimum kaçışı için iki katmanlı strateji:
        1. Random perturbation (ilk APF_STUCK_THRESHOLD adım)
        2. Tanjant kaçış (random başarısızsa)
    """

    def __init__(self, goal: Tuple[float, float], rng: np.random.Generator):
        self.goal = np.array(goal, dtype=float)
        self.rng = rng
        self.stuck_counter = 0
        self.escape_mode = 'none'  # 'none' | 'random' | 'tangent'

    # ------------------------------------------------------------------
    def compute_attractive(self, pos: np.ndarray) -> np.ndarray:
        """Hibrit çekici kuvvet: parabolik (yakın) + konik (uzak). Spec §9.1.1."""
        diff = self.goal - pos
        d = float(np.linalg.norm(diff))
        if d < 1e-9:
            return np.zeros(2)
        if d <= APF_D_GOAL_STAR:
            return APF_K_ATT * diff
        else:
            return APF_K_ATT * APF_D_GOAL_STAR * diff / d

    # ------------------------------------------------------------------
    def compute_repulsive(self, robot_pose: RobotState, scan: LidarScan) -> np.ndarray:
        """LiDAR ışınlarından itici kuvvet topla. Spec §9.1.1."""
        F = np.zeros(2)
        for alpha, d, is_max in zip(scan.angles, scan.ranges, scan.is_max_range):
            if is_max or d > APF_D_0:
                continue
            phi = robot_pose.theta + alpha
            # Engelden robota doğru birim vektör
            n_hat = np.array([-np.cos(phi), -np.sin(phi)])
            magnitude = APF_K_REP * (1.0 / d - 1.0 / APF_D_0) / (d * d)
            F += magnitude * n_hat
        return F

    # ------------------------------------------------------------------
    def detect_local_minimum(self, F_net: np.ndarray, d_goal: float) -> bool:
        """Kuvvet küçük + hedef uzak → yerel minimum. Spec §9.1.2."""
        return float(np.linalg.norm(F_net)) < APF_F_MIN and d_goal > GOAL_TOLERANCE

    # ------------------------------------------------------------------
    def apply_escape(
        self, F_net: np.ndarray, scan: LidarScan, robot_pose: RobotState
    ) -> np.ndarray:
        """Yerel minimum kaçış stratejisi. Spec §9.1.3."""
        if self.stuck_counter < 2 * APF_STUCK_THRESHOLD:
            # Random perturbation
            angle = self.rng.uniform(-np.pi, np.pi)
            F_kick = APF_F_KICK * np.array([np.cos(angle), np.sin(angle)])
            self.escape_mode = 'random'
            return F_net + F_kick
        else:
            # Tanjant kaçış: en yakın engelin yüzeyi boyunca
            min_idx = int(np.argmin(scan.ranges))
            phi = robot_pose.theta + scan.angles[min_idx]
            n_hat = np.array([-np.cos(phi), -np.sin(phi)])  # engelden robota
            t_hat = np.array([-n_hat[1], n_hat[0]])          # 90° dönmüş

            # Hedefe daha yakın tanjant yönünü seç
            goal_dir = self.goal - np.array([robot_pose.x, robot_pose.y])
            goal_dir = goal_dir / (float(np.linalg.norm(goal_dir)) + 1e-9)
            if np.dot(t_hat, goal_dir) < 0:
                t_hat = -t_hat

            self.escape_mode = 'tangent'
            return F_net + APF_F_KICK * t_hat

    # ------------------------------------------------------------------
    def compute_command(
        self, robot_pose: RobotState, scan: LidarScan
    ) -> Tuple[float, float]:
        """(v, ω) kontrol komutu hesapla. Spec §9.1.3."""
        pos = np.array([robot_pose.x, robot_pose.y])
        d_goal = float(np.linalg.norm(self.goal - pos))

        # EKF pozisyon kayması nedeniyle yanlış erken durmayı önlemek için
        # hedef denetimi main.py'de ground truth ile yapılır; burada sadece
        # çok küçük mesafelerde (pratik sıfır) komutu durduruyoruz.
        if d_goal < GOAL_TOLERANCE:
            return 0.0, 0.0

        F_att = self.compute_attractive(pos)
        F_rep = self.compute_repulsive(robot_pose, scan)
        F_net = F_att + F_rep

        # Yerel minimum tespiti
        if self.detect_local_minimum(F_net, d_goal):
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0
            self.escape_mode = 'none'

        if self.stuck_counter > APF_STUCK_THRESHOLD:
            F_net = self.apply_escape(F_net, scan, robot_pose)

        # Non-holonomic dönüşüm
        phi_F = float(np.arctan2(F_net[1], F_net[0]))
        delta_phi = wrap_angle(phi_F - robot_pose.theta)

        omega = APF_K_OMEGA * delta_phi

        if abs(delta_phi) < np.pi / 2:
            F_mag = float(np.linalg.norm(F_net))
            v = V_MAX * np.cos(delta_phi) * min(F_mag / APF_F_REF, 1.0)
        else:
            v = 0.0

        v = float(np.clip(v, 0.0, V_MAX))
        omega = float(np.clip(omega, -OMEGA_MAX, OMEGA_MAX))
        return v, omega
