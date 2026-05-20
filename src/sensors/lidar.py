"""2B LiDAR sensör simülatörü ve ışın-engel kesişim fonksiyonları."""
from dataclasses import dataclass
from typing import List, Optional, TYPE_CHECKING

import numpy as np

from src.core.robot import RobotState
from src.config import (
    LIDAR_N_RAYS, LIDAR_ANGLE_RES, LIDAR_D_MIN, LIDAR_D_MAX,
    LIDAR_SIGMA_D, LIDAR_P_OUTLIER, LIDAR_RANGE_THRESHOLD,
)

if TYPE_CHECKING:
    from src.scenarios.definitions import Obstacle


# ---------------------------------------------------------------------------
# Işın-engel kesişim fonksiyonları (modül-level, saf)
# ---------------------------------------------------------------------------

def intersect_ray_circle(
    ox: float, oy: float,
    phi: float,
    cx: float, cy: float,
    r: float,
) -> Optional[float]:
    """Işın-daire en yakın kesişim mesafesini döndür. Yoksa None.

    Quadratic equation:
        a = 1
        b = -2 * (cos(φ)*(cx-ox) + sin(φ)*(cy-oy))
        c = (cx-ox)² + (cy-oy)² - r²
    En küçük pozitif kök döndürülür.
    """
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    dx = cx - ox
    dy = cy - oy

    b = -2.0 * (cos_phi * dx + sin_phi * dy)
    c = dx * dx + dy * dy - r * r

    disc = b * b - 4.0 * c      # a = 1
    if disc < 0:
        return None

    sqrt_disc = np.sqrt(disc)
    t1 = (-b - sqrt_disc) / 2.0
    t2 = (-b + sqrt_disc) / 2.0

    if t1 > 0:
        return t1
    if t2 > 0:
        return t2
    return None


def intersect_ray_segment(
    ox: float, oy: float,
    phi: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> Optional[float]:
    """Işın-segment kesişim mesafesi.

    Linear system (Cramer):
        [cos(φ)  -(bx-ax)] [t]   [ax - ox]
        [sin(φ)  -(by-ay)] [s] = [ay - oy]

    Geçerli kesişim: t > 0 AND 0 ≤ s ≤ 1
    """
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    dx_seg = bx - ax
    dy_seg = by - ay

    det = cos_phi * (-dy_seg) - sin_phi * (-dx_seg)
    if abs(det) < 1e-9:
        return None  # Paralel

    rhs_x = ax - ox
    rhs_y = ay - oy

    t = (rhs_x * (-dy_seg) - rhs_y * (-dx_seg)) / det
    s = (cos_phi * rhs_y - sin_phi * rhs_x) / det

    if t > 0 and 0.0 <= s <= 1.0:
        return t
    return None


def intersect_ray_rectangle(
    ox: float, oy: float,
    phi: float,
    cx: float, cy: float,
    w: float, h: float,
) -> Optional[float]:
    """Dikdörtgeni 4 segmente böl, en yakın kesişimi döndür."""
    half_w = w / 2.0
    half_h = h / 2.0

    p1 = (cx - half_w, cy - half_h)
    p2 = (cx + half_w, cy - half_h)
    p3 = (cx + half_w, cy + half_h)
    p4 = (cx - half_w, cy + half_h)

    segments = [(p1, p2), (p2, p3), (p3, p4), (p4, p1)]

    min_t = None
    for (a, b) in segments:
        t = intersect_ray_segment(ox, oy, phi, a[0], a[1], b[0], b[1])
        if t is not None and (min_t is None or t < min_t):
            min_t = t

    return min_t


# ---------------------------------------------------------------------------
# LiDAR veri yapısı ve sınıfı
# ---------------------------------------------------------------------------

@dataclass
class LidarScan:
    """Tek bir LiDAR taramasını temsil eder.

    Attributes:
        angles:       Işın açıları [rad], robot çerçevesinde, [-π, π]
        ranges:       Mesafe ölçümleri [m]
        is_max_range: True ise ışın menzile takıldı (engel yok)
    """
    angles: np.ndarray        # Shape: (N,)
    ranges: np.ndarray        # Shape: (N,)
    is_max_range: np.ndarray  # Shape: (N,), bool


class Lidar:
    """2B LiDAR sensör simülatörü.

    Ground truth robot pozunu ve engel listesini alır, gürültülü mesafe
    ölçümleri üretir.
    """

    def __init__(self, rng: np.random.Generator):
        """
        Args:
            rng: NumPy random generator (np.random.default_rng(seed)).
        """
        self.rng = rng
        self.angles = np.array([
            i * LIDAR_ANGLE_RES - np.pi
            for i in range(LIDAR_N_RAYS)
        ])

    def scan(
        self,
        robot_pose: RobotState,
        obstacles: List['Obstacle'],
    ) -> LidarScan:
        """Ham LiDAR taraması üret.

        ⚠️ robot_pose MUTLAKA ground truth olmalı, EKF tahmini değil!
        """
        ranges = np.zeros(LIDAR_N_RAYS)
        is_max = np.zeros(LIDAR_N_RAYS, dtype=bool)

        for i, alpha in enumerate(self.angles):
            phi = robot_pose.theta + alpha

            d_true = LIDAR_D_MAX
            for obs in obstacles:
                t = obs.ray_intersect(robot_pose.x, robot_pose.y, phi)
                if t is not None and 0 < t < d_true:
                    d_true = t

            if self.rng.random() < LIDAR_P_OUTLIER:
                d_meas = self.rng.uniform(LIDAR_D_MIN, LIDAR_D_MAX)
            else:
                d_meas = d_true + self.rng.normal(0, LIDAR_SIGMA_D)

            d_meas = float(np.clip(d_meas, LIDAR_D_MIN, LIDAR_D_MAX))
            ranges[i] = d_meas
            is_max[i] = d_meas > LIDAR_RANGE_THRESHOLD * LIDAR_D_MAX

        return LidarScan(
            angles=self.angles.copy(),
            ranges=ranges,
            is_max_range=is_max,
        )

    @staticmethod
    def filter(scan: LidarScan) -> LidarScan:
        """Ham veriyi filtrele: menzil + medyan.

        Saf fonksiyon — orijinal scan değişmez.
        """
        valid = (scan.ranges > LIDAR_D_MIN) & \
                (scan.ranges < LIDAR_RANGE_THRESHOLD * LIDAR_D_MAX)

        ranges_filtered = scan.ranges.copy()
        n = len(scan.ranges)
        for i in range(n):
            if valid[i]:
                window = [
                    scan.ranges[(i - 1) % n],
                    scan.ranges[i],
                    scan.ranges[(i + 1) % n],
                ]
                ranges_filtered[i] = float(np.median(window))

        return LidarScan(
            angles=scan.angles.copy(),
            ranges=ranges_filtered,
            is_max_range=scan.is_max_range.copy(),
        )
