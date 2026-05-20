"""Simülasyon orkestratörü. Spec §13."""
from typing import Any, Dict

import numpy as np

from src.config import DT, NEAR_GOAL_DURATION
from src.core.robot import Robot, RobotState
from src.localization.dead_reckoning import DeadReckoning
from src.localization.ekf import EKF
from src.mapping.occupancy_grid import OccupancyGrid
from src.navigation.apf import APFNavigator
from src.navigation.vfh import VFHNavigator
from src.scenarios.definitions import CircleObstacle, RectangleObstacle, Scenario
from src.sensors.encoder import Encoder
from src.sensors.imu import IMU
from src.sensors.lidar import Lidar


# ---------------------------------------------------------------------------
# Yardımcı
# ---------------------------------------------------------------------------

def _in_collision(x: float, y: float, obstacles) -> bool:
    """Robot merkezi engelin geometrik sınırı içine girdi mi?"""
    for obs in obstacles:
        if isinstance(obs, CircleObstacle):
            if (x - obs.cx) ** 2 + (y - obs.cy) ** 2 <= obs.r ** 2:
                return True
        elif isinstance(obs, RectangleObstacle):
            if abs(x - obs.cx) <= obs.w / 2 and abs(y - obs.cy) <= obs.h / 2:
                return True
    return False


# ---------------------------------------------------------------------------
# Ana simülasyon fonksiyonu
# ---------------------------------------------------------------------------

def run_simulation(
    scenario: Scenario,
    navigator: str = 'dummy',
    seed: int = 42,
    enable_mapping: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Tek bir simülasyon koşturması.

    Args:
        scenario:       Senaryo nesnesi
        navigator:      'dummy' (sabit v=0.1, ω=0) — APF/VFH sonra eklenecek
        seed:           Rastgele tohum (tekrarlanabilirlik)
        enable_mapping: Occupancy grid aktif mi? (Adım 10'a kadar False)
        verbose:        Adım adım log

    Returns:
        Sonuç sözlüğü:
            'success'          : bool — hedefe ulaşıldı mı
            'collision'        : bool — engele çarpıldı mı
            'true_states'      : (T, 3) — ground truth [x, y, θ]
            'dr_states'        : (T, 3) — dead reckoning tahmini
            'ekf_states'       : (T, 3) — EKF tahmini
            'ekf_covariances'  : (T, 3, 3)
            'grid_snapshots'   : [] (mapping devre dışı)
            'commands'         : (T, 2) — [v, ω] komut izi
            'times'            : (T,) — zaman damgaları
            'time_to_goal'     : float
    """
    if navigator.upper() not in ('DUMMY', 'APF', 'VFH'):
        raise ValueError(f"Bilinmeyen navigator: '{navigator}'. Desteklenenler: dummy, APF, VFH.")

    rng = np.random.default_rng(seed)

    # --- Başlangıç ---
    start = RobotState(*scenario.start)
    robot_true = Robot(RobotState(*scenario.start))
    dr  = DeadReckoning(RobotState(*scenario.start))
    ekf = EKF(RobotState(*scenario.start))

    lidar   = Lidar(rng=rng)
    imu     = IMU(rng=rng)
    encoder = Encoder(rng=rng)

    apf = APFNavigator(scenario.goal, rng=rng) if navigator.upper() == 'APF' else None
    vfh = VFHNavigator(scenario.goal)          if navigator.upper() == 'VFH' else None

    grid = OccupancyGrid(scenario.world_size) if enable_mapping else None

    # --- Log listeleri ---
    true_states:    list = []
    dr_states:      list = []
    ekf_states:     list = []
    ekf_covs:       list = []
    commands:       list = []
    times:          list = []
    grid_snapshots: list = []

    goal_reached       = False
    collision          = False
    near_goal_steps    = 0
    convergence_reason = None
    n_steps = int(scenario.max_time / DT)
    snap_steps = {0, n_steps // 2, n_steps - 1}  # 0%, 50%, 100%

    for step in range(n_steps):
        t = step * DT

        # 1. Sense (ground truth pozdan)
        scan_raw      = lidar.scan(robot_true.state, scenario.obstacles)
        scan_filtered = Lidar.filter(scan_raw)
        z_imu         = imu.measure(robot_true.state)

        # 2. Komut
        if navigator.upper() == 'APF':
            v_cmd, omega_cmd = apf.compute_command(ekf.get_state(), scan_filtered)
        elif navigator.upper() == 'VFH':
            v_cmd, omega_cmd = vfh.compute_command(ekf.get_state(), scan_filtered)
        else:
            v_cmd, omega_cmd = 0.1, 0.0

        # 3. Hedef kontrolü (EKF pozdan, spec §2.2) — iki katmanlı
        pos_ekf    = np.array([ekf.get_state().x, ekf.get_state().y])
        d_goal_ekf = float(np.linalg.norm(np.array(scenario.goal) - pos_ekf))

        # Katman 1: Sıkı varış (EKF hedefin üstünde)
        if d_goal_ekf < scenario.goal_tolerance:
            goal_reached       = True
            convergence_reason = 'strict'
            if verbose:
                print(f"[t={t:.2f}s] Strict goal reached, d_ekf={d_goal_ekf:.3f}m")
            break

        # Katman 2: Yakınsama varışı — EKF yakın bölgede 5s kaldıysa ulaşmış sayılır
        if d_goal_ekf < scenario.goal_tolerance * 2.0:
            near_goal_steps += 1
            if near_goal_steps >= int(NEAR_GOAL_DURATION / DT):
                goal_reached       = True
                convergence_reason = 'convergence'
                if verbose:
                    print(f"[t={t:.2f}s] Convergence goal reached, "
                          f"d_ekf={d_goal_ekf:.3f}m")
                break
        else:
            near_goal_steps = 0

        # 4. Encoder ölçümü (komut + gürültü)
        v_enc, omega_enc = encoder.measure(v_cmd, omega_cmd)

        # 5. Ground truth ilerle
        robot_true.step(v_cmd, omega_cmd)

        # 6. Çarpışma kontrolü
        if _in_collision(robot_true.state.x, robot_true.state.y, scenario.obstacles):
            collision = True
            if verbose:
                print(f"[t={t:.2f}s] Çarpışma! "
                      f"pos=({robot_true.state.x:.2f},{robot_true.state.y:.2f})")
            break

        # 7. DR + EKF güncelle
        dr.update(v_enc, omega_enc)
        ekf.step(v_enc, omega_enc, z_imu)

        # 8. Occupancy grid güncelle (EKF pozu ile)
        if grid is not None:
            grid.update(ekf.get_state(), scan_filtered)
            if step in snap_steps:
                grid_snapshots.append(grid.grid.copy())

        # 9. Log
        true_states.append(robot_true.state.as_array())
        dr_states.append(dr.state.as_array())
        ekf_states.append(ekf.get_state().as_array())
        ekf_covs.append(ekf.get_covariance())
        commands.append([v_cmd, omega_cmd])
        times.append(t)

        if verbose and step % 50 == 0:
            print(f"[t={t:.1f}s] pos=({robot_true.state.x:.2f},{robot_true.state.y:.2f}) "
                  f"ekf_θ={ekf.x[2]:.3f}")

    def _to_arr(lst, fallback_shape):
        return np.array(lst) if lst else np.zeros(fallback_shape)

    _final_true = np.array([robot_true.state.x, robot_true.state.y])
    _final_ekf  = np.array([ekf.get_state().x,  ekf.get_state().y])
    _goal       = np.array(scenario.goal)

    return {
        'success':            goal_reached,
        'collision':          collision,
        'true_states':        _to_arr(true_states, (0, 3)),
        'dr_states':          _to_arr(dr_states,   (0, 3)),
        'ekf_states':         _to_arr(ekf_states,  (0, 3)),
        'ekf_covariances':    _to_arr(ekf_covs,    (0, 3, 3)),
        'grid_snapshots':     grid_snapshots,
        'commands':           _to_arr(commands,     (0, 2)),
        'times':              _to_arr(times,        (0,)),
        'time_to_goal':       times[-1] if goal_reached else scenario.max_time,
        'final_true_pose':    robot_true.state.as_array(),
        'final_ekf_pose':     ekf.get_state().as_array(),
        'goal_distance_true': float(np.linalg.norm(_goal - _final_true)),
        'goal_distance_ekf':  float(np.linalg.norm(_goal - _final_ekf)),
        'convergence_reason': convergence_reason,
    }
