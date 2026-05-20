"""Log-odds tabanlı 2B meşguliyet ızgarası. Spec §8."""
import numpy as np
from typing import Tuple

from src.core.robot import RobotState
from src.core.utils import bresenham, in_grid_bounds, logodds_to_prob, world_to_grid
from src.sensors.lidar import LidarScan
from src.config import (
    GRID_RESOLUTION, WORLD_SIZE,
    L_FREE, L_MAX, L_MIN, L_0, L_OCC,
)


class OccupancyGrid:
    """Log-odds tabanlı 2B meşguliyet ızgarası.

    Sadece görselleştirme ve harita çıktısı için kullanılır.
    Lokalizasyon veya navigasyon için KULLANILMAZ.
    """

    def __init__(self, world_size: Tuple[float, float] = WORLD_SIZE):
        self.resolution = GRID_RESOLUTION
        self.origin = (0.0, 0.0)

        self.width  = int(world_size[0] / self.resolution)   # i ekseni (x)
        self.height = int(world_size[1] / self.resolution)   # j ekseni (y)

        # Log-odds dizisi, başlangıçta tümü L_0 = 0  (P = 0.5)
        self.grid = np.full((self.height, self.width), L_0, dtype=np.float64)

    # ------------------------------------------------------------------
    def update(self, robot_pose: RobotState, scan: LidarScan) -> None:
        """LiDAR taramasını haritaya entegre et.

        ⚠️ robot_pose EKF tahmini olmalı (caller sorumluluğu).
        """
        rx, ry, rtheta = robot_pose.x, robot_pose.y, robot_pose.theta
        i_r, j_r = world_to_grid(rx, ry, self.origin, self.resolution)

        shape = self.grid.shape  # (height, width) = (j_max, i_max)

        for alpha, d, is_max in zip(scan.angles, scan.ranges, scan.is_max_range):
            phi = rtheta + alpha
            ex = rx + d * np.cos(phi)
            ey = ry + d * np.sin(phi)
            i_e, j_e = world_to_grid(ex, ey, self.origin, self.resolution)

            cells = bresenham(i_r, j_r, i_e, j_e)

            # Sınır içi hücreleri filtrele
            cells_valid = [
                (i, j) for (i, j) in cells
                if in_grid_bounds(i, j, shape)
            ]

            if not cells_valid:
                continue

            if is_max:
                # Menzile takılı: son hücre dahil hepsi boş
                for (i, j) in cells_valid:
                    self.grid[j, i] += L_FREE
            else:
                # Engel gözlemi: son hariç boş, son engel
                for (i, j) in cells_valid[:-1]:
                    self.grid[j, i] += L_FREE
                i_last, j_last = cells_valid[-1]
                self.grid[j_last, i_last] += L_OCC

        # Doyma sınırları
        np.clip(self.grid, L_MIN, L_MAX, out=self.grid)

    # ------------------------------------------------------------------
    def get_probability_map(self) -> np.ndarray:
        """Log-odds → olasılık, görselleştirme için."""
        return logodds_to_prob(self.grid)

    def get_explored_ratio(self) -> float:
        """P değeri 0.5'ten uzak (|P - 0.5| > 0.1) hücrelerin oranı."""
        prob = self.get_probability_map()
        explored = (np.abs(prob - 0.5) > 0.1).sum()
        return float(explored / self.grid.size)
