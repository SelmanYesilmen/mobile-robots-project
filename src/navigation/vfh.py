"""Vector Field Histogram+ (VFH+) navigatörü. Spec §9.2."""
import numpy as np
from math import ceil, asin
from typing import List, Optional, Tuple

from src.core.robot import RobotState
from src.core.utils import wrap_angle
from src.sensors.lidar import LidarScan
from src.config import (
    VFH_N_SECTORS, VFH_SECTOR_RES, VFH_SAFETY_MARGIN,
    VFH_TAU_LOW, VFH_TAU_HIGH, VFH_S_MAX, VFH_K_OMEGA,
    LIDAR_D_MAX, ROBOT_RADIUS,
    V_MAX, OMEGA_MAX, GOAL_TOLERANCE,
)


class VFHNavigator:
    """VFH+ tabanlı reaktif navigatör. Spec §9.2."""

    def __init__(self, goal: Tuple[float, float]):
        self.goal           = np.array(goal, dtype=float)
        self.H_b_prev       = np.zeros(VFH_N_SECTORS, dtype=int)
        self.r_eff          = ROBOT_RADIUS + VFH_SAFETY_MARGIN
        self.escape_counter = 0
        self.last_positions: list = []   # son 30 pozisyon (donma tespiti)

    # ------------------------------------------------------------------
    def build_histogram(self, scan: LidarScan) -> np.ndarray:
        """Polar engel yoğunluk histogramı. Spec §9.2.1.

        Her LiDAR ışını için:
          - Ağırlık m = (D_MAX - d)^2  (yakın engel daha ağır)
          - Genişleme açısı gamma = arcsin(r_eff / d)  (robot yarıçapı koruma marjı)
          - Etkilenen sektörlere m eklenir (modular wrap-around)
        """
        H = np.zeros(VFH_N_SECTORS)
        for alpha, d, is_max in zip(scan.angles, scan.ranges, scan.is_max_range):
            if is_max or d >= LIDAR_D_MAX:
                continue
            m = (LIDAR_D_MAX - d) ** 2
            # Çok yakın engel: geniş açı ama tüm histogramı doldurmasın.
            # π*0.4 ≈ ~29 sektör; birden fazla yakın ışın olsa bile
            # bazı sektörler açık kalabilir.
            if d <= self.r_eff:
                gamma = np.pi * 0.4
            else:
                gamma = asin(min(self.r_eff / d, 1.0))
            k_center = int(((alpha + np.pi) / (2 * np.pi)) * VFH_N_SECTORS) % VFH_N_SECTORS
            n_aff = int(ceil(gamma / VFH_SECTOR_RES))
            for offset in range(-n_aff, n_aff + 1):
                k = (k_center + offset) % VFH_N_SECTORS
                H[k] += m
        return H

    # ------------------------------------------------------------------
    def binarize_histogram(self, H: np.ndarray) -> np.ndarray:
        """Histerezisli ikili histogram. Spec §9.2.2.

        TAU_HIGH üstü → bloke, TAU_LOW altı → açık,
        arada → önceki binary değer korunur (salınım önleme).
        """
        H_b = self.H_b_prev.copy()
        for k in range(VFH_N_SECTORS):
            if H[k] > VFH_TAU_HIGH:
                H_b[k] = 1
            elif H[k] < VFH_TAU_LOW:
                H_b[k] = 0
            # else: H_b[k] = H_b_prev[k]
        self.H_b_prev = H_b.copy()
        return H_b

    # ------------------------------------------------------------------
    def find_valleys(self, H_b: np.ndarray) -> List[Tuple[int, int]]:
        """Açık sektör gruplarını (vadileri) bul. Spec §9.2.3.

        İlk bloke sektörden başlanarak dairesel tarama yapılır.
        Bu yaklaşım wrap-around vadiyi bölmez ve dedup gerekmez.
        """
        n = VFH_N_SECTORS

        if np.all(H_b == 0):
            return [(0, n - 1)]
        if np.all(H_b == 1):
            return []

        first_blocked = int(np.argmax(H_b))  # ilk '1' konumu

        valleys: List[Tuple[int, int]] = []
        in_valley = False
        val_start = -1

        for step in range(n):
            k = (first_blocked + step) % n
            if H_b[k] == 0:
                if not in_valley:
                    in_valley = True
                    val_start = k
            else:
                if in_valley:
                    val_end = (first_blocked + step - 1) % n
                    valleys.append((val_start, val_end))
                    in_valley = False

        if in_valley:
            val_end = (first_blocked + n - 1) % n
            valleys.append((val_start, val_end))

        return valleys

    # ------------------------------------------------------------------
    def select_target_sector(
        self,
        H_b: np.ndarray,
        valleys: List[Tuple[int, int]],
        robot_pose: RobotState,
    ) -> Optional[int]:
        """Hedefe en yakın açık sektörü seç. Spec §9.2.4.

        Geniş vadide (width > S_MAX): k_target'a yakın kenara yaslan.
        Dar vadide: orta noktayı seç.
        Tüm adaylar arasından k_target'a en yakın olanı döndür.
        """
        if not valleys:
            return None

        n = VFH_N_SECTORS
        phi_goal = float(np.arctan2(
            self.goal[1] - robot_pose.y,
            self.goal[0] - robot_pose.x,
        ))
        delta_to_goal = wrap_angle(phi_goal - robot_pose.theta)
        k_target = int(((delta_to_goal + np.pi) / (2 * np.pi)) * n) % n

        best_k: Optional[int] = None
        best_dist = float('inf')

        for k_l, k_r in valleys:
            # Vadi genişliği (dairesel)
            if k_l <= k_r:
                width = k_r - k_l + 1
            else:
                width = (n - k_l) + k_r + 1

            if width > VFH_S_MAX:
                # Vadiyi lineer hale getir (wrap-around'u aç)
                if k_l <= k_r:
                    valley_sectors = list(range(k_l, k_r + 1))
                else:
                    valley_sectors = list(range(k_l, n)) + list(range(0, k_r + 1))

                margin = VFH_S_MAX // 2
                if k_target in valley_sectors:
                    idx_in_valley = valley_sectors.index(k_target)
                    if idx_in_valley >= margin and idx_in_valley < len(valley_sectors) - margin:
                        k_c = k_target  # güvenli iç bölge → direkt hedefe git
                    elif idx_in_valley < margin:
                        k_c = valley_sectors[margin]
                    else:
                        k_c = valley_sectors[len(valley_sectors) - 1 - margin]
                else:
                    d_to_l = min((k_l - k_target) % n, (k_target - k_l) % n)
                    d_to_r = min((k_r - k_target) % n, (k_target - k_r) % n)
                    if d_to_l <= d_to_r:
                        k_c = valley_sectors[margin] if len(valley_sectors) > margin else valley_sectors[0]
                    else:
                        k_c = valley_sectors[len(valley_sectors) - 1 - margin] if len(valley_sectors) > margin else valley_sectors[-1]
            else:
                # Dar vadi: orta nokta
                if k_l <= k_r:
                    k_c = (k_l + k_r) // 2
                else:
                    k_c = ((k_l + k_r + n) // 2) % n

            dist = min((k_c - k_target) % n, (k_target - k_c) % n)
            if dist < best_dist:
                best_dist = dist
                best_k = k_c

        return best_k

    # ------------------------------------------------------------------
    def compute_command(
        self, robot_pose: RobotState, scan: LidarScan
    ) -> Tuple[float, float]:
        """(v, ω) kontrol komutu. Spec §9.2.5."""
        pos    = np.array([robot_pose.x, robot_pose.y])
        d_goal = float(np.linalg.norm(self.goal - pos))

        if d_goal < GOAL_TOLERANCE:
            return 0.0, 0.0

        # Donma tespiti: son 30 adımda < 0.1m hareket → escape_counter artır
        self.last_positions.append(pos.copy())
        if len(self.last_positions) > 30:
            self.last_positions.pop(0)
            movement = float(np.linalg.norm(
                self.last_positions[-1] - self.last_positions[0]
            ))
            if movement < 0.1:
                self.escape_counter += 1
            else:
                self.escape_counter = 0

        H      = self.build_histogram(scan)
        H_b    = self.binarize_histogram(H)
        vals   = self.find_valleys(H_b)
        k_star = self.select_target_sector(H_b, vals, robot_pose)

        if k_star is None:
            # Tüm sektörler bloke: en düşük H yönüne akıllı kaçış
            k_escape = int(np.argmin(H))
            # Uzun süre takılıysa diğer yana dönmeyi dene
            if self.escape_counter > 50:
                k_escape = int(np.argmin(H[::-1]))  # ters yön
                k_escape = VFH_N_SECTORS - 1 - k_escape
            escape_angle = k_escape * VFH_SECTOR_RES - np.pi
            omega = float(np.clip(VFH_K_OMEGA * escape_angle, -OMEGA_MAX, OMEGA_MAX))
            v = 0.0 if abs(escape_angle) > np.pi / 2 else V_MAX * 0.15
            return float(v), float(omega)

        # Robot çerçevesinde hedef yönü: k_star → açıya çevir
        target_angle_robot = k_star * VFH_SECTOR_RES - np.pi
        delta_phi = target_angle_robot

        omega = float(np.clip(VFH_K_OMEGA * delta_phi, -OMEGA_MAX, OMEGA_MAX))

        # Hız: engel yoğunluğu + dönüş faktörü
        H_max = float(H.max())
        density_factor  = max(0.0, 1.0 - H[k_star] / H_max) if H_max > 0.0 else 1.0
        steering_factor = max(0.0, 1.0 - abs(delta_phi) / np.pi)
        v = float(np.clip(V_MAX * density_factor * steering_factor, 0.0, V_MAX))

        return v, omega
