"""Performans metrikleri ve Monte Carlo toplulaştırma. Spec §11."""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.core.utils import wrap_angle
from src.scenarios.definitions import CircleObstacle, RectangleObstacle
from src.config import ROBOT_RADIUS


# ---------------------------------------------------------------------------
# Temel metrik fonksiyonları
# ---------------------------------------------------------------------------

def compute_position_error(true_pose, est_pose) -> float:
    """İki pose arasındaki Öklid pozisyon hatası [m]."""
    return float(np.hypot(true_pose[0] - est_pose[0], true_pose[1] - est_pose[1]))


def compute_theta_error(true_theta: float, est_theta: float) -> float:
    """Açı hatası, -π…π'ye sarılmış [rad]."""
    return float(abs(wrap_angle(true_theta - est_theta)))


def rmse(values) -> float:
    """Karekök Ortalama Kare Hata."""
    arr = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(arr ** 2)))


def mae(values) -> float:
    """Ortalama Mutlak Hata."""
    arr = np.asarray(values, dtype=float)
    return float(np.mean(np.abs(arr)))


def compute_path_length(positions) -> float:
    """Pozisyon dizisinin toplam yol uzunluğu [m]."""
    pts = np.asarray(positions, dtype=float)
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts[:, :2], axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def distance_point_to_obstacle(px: float, py: float, obs) -> float:
    """Noktadan engele en kısa mesafe [m].

    CircleObstacle  → merkeze mesafe - yarıçap (min 0)
    RectangleObstacle → AABB box mesafesi
    """
    if isinstance(obs, CircleObstacle):
        return max(0.0, float(np.hypot(px - obs.cx, py - obs.cy)) - obs.r)
    if isinstance(obs, RectangleObstacle):
        dx = max(0.0, abs(px - obs.cx) - obs.w / 2.0)
        dy = max(0.0, abs(py - obs.cy) - obs.h / 2.0)
        return float(np.hypot(dx, dy))
    return float('inf')


def compute_min_obstacle_distance(positions, obstacles) -> float:
    """Tüm yol boyunca global minimum engel mesafesi [m]."""
    pts = np.asarray(positions, dtype=float)
    if len(pts) == 0 or not obstacles:
        return float('inf')
    min_d = float('inf')
    for px, py in pts[:, :2]:
        for obs in obstacles:
            d = distance_point_to_obstacle(float(px), float(py), obs)
            if d < min_d:
                min_d = d
    return min_d


# ---------------------------------------------------------------------------
# RunMetrics dataclass
# ---------------------------------------------------------------------------

@dataclass
class RunMetrics:
    """Tek bir simülasyon koşturmasının metrikleri. Spec §11.1."""
    success:              bool
    collision:            bool
    time_to_goal:         float
    path_length:          float
    min_obstacle_distance: float
    rms_omega:            float
    rmse_pos_dr:          float
    rmse_pos_ekf:         float
    mae_pos_dr:           float
    mae_pos_ekf:          float
    rmse_theta_dr:        float
    rmse_theta_ekf:       float
    max_error_dr:         float
    max_error_ekf:        float


# ---------------------------------------------------------------------------
# Sonuçtan metrik çıkar
# ---------------------------------------------------------------------------

def extract_metrics_from_result(result: dict, scenario) -> RunMetrics:
    """run_simulation çıktısından RunMetrics hesapla."""
    T = result['true_states']    # (N, 3)
    D = result['dr_states']      # (N, 3)
    E = result['ekf_states']     # (N, 3)
    cmds = result['commands']    # (N, 2)

    # Pozisyon hataları (her adımda Öklid mesafesi)
    e_pos_dr  = np.hypot(T[:, 0] - D[:, 0], T[:, 1] - D[:, 1])
    e_pos_ekf = np.hypot(T[:, 0] - E[:, 0], T[:, 1] - E[:, 1])

    # Açı hataları
    e_th_dr  = np.array([compute_theta_error(T[i, 2], D[i, 2]) for i in range(len(T))])
    e_th_ekf = np.array([compute_theta_error(T[i, 2], E[i, 2]) for i in range(len(T))])

    # Çarpışma: main.py'deki collision veya min_dist < ROBOT_RADIUS
    min_d = compute_min_obstacle_distance(T, scenario.obstacles)
    collision = bool(result.get('collision', False)) or (min_d < ROBOT_RADIUS)

    return RunMetrics(
        success               = bool(result['success']),
        collision             = collision,
        time_to_goal          = float(result['time_to_goal']),
        path_length           = compute_path_length(T),
        min_obstacle_distance = min_d,
        rms_omega             = float(rmse(cmds[:, 1])) if len(cmds) > 0 else 0.0,
        rmse_pos_dr           = float(rmse(e_pos_dr)),
        rmse_pos_ekf          = float(rmse(e_pos_ekf)),
        mae_pos_dr            = float(mae(e_pos_dr)),
        mae_pos_ekf           = float(mae(e_pos_ekf)),
        rmse_theta_dr         = float(rmse(e_th_dr)),
        rmse_theta_ekf        = float(rmse(e_th_ekf)),
        max_error_dr          = float(np.max(e_pos_dr)) if len(e_pos_dr) > 0 else 0.0,
        max_error_ekf         = float(np.max(e_pos_ekf)) if len(e_pos_ekf) > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# Monte Carlo toplulaştırma
# ---------------------------------------------------------------------------

def aggregate_monte_carlo(runs: List[RunMetrics]) -> dict:
    """Bir koşturma listesinden istatistiksel özet üret."""
    if not runs:
        return {}

    n = len(runs)
    success_flags = [r.success for r in runs]
    success_rate  = float(sum(success_flags)) / n

    def _stats(vals):
        a = np.array(vals, dtype=float)
        return {'mean': float(np.mean(a)), 'std': float(np.std(a))}

    # Başarılı koşturmalar için zaman istatistiği
    t_success = [r.time_to_goal for r in runs if r.success]

    ekf_improvement = [
        (r.rmse_pos_dr - r.rmse_pos_ekf) / r.rmse_pos_dr * 100.0
        if r.rmse_pos_dr > 0 else 0.0
        for r in runs
    ]

    return {
        'n_runs':                  n,
        'success_rate':            success_rate,
        'n_success':               int(sum(success_flags)),
        'collision_rate':          float(sum(r.collision for r in runs)) / n,
        'time_to_goal':            _stats([r.time_to_goal for r in runs]),
        'time_to_goal_success':    _stats(t_success) if t_success else None,
        'path_length':             _stats([r.path_length for r in runs]),
        'min_obstacle_distance':   _stats([r.min_obstacle_distance for r in runs]),
        'rms_omega':               _stats([r.rms_omega for r in runs]),
        'rmse_pos_dr':             _stats([r.rmse_pos_dr for r in runs]),
        'rmse_pos_ekf':            _stats([r.rmse_pos_ekf for r in runs]),
        'mae_pos_dr':              _stats([r.mae_pos_dr for r in runs]),
        'mae_pos_ekf':             _stats([r.mae_pos_ekf for r in runs]),
        'rmse_theta_dr':           _stats([r.rmse_theta_dr for r in runs]),
        'rmse_theta_ekf':          _stats([r.rmse_theta_ekf for r in runs]),
        'max_error_dr':            _stats([r.max_error_dr for r in runs]),
        'max_error_ekf':           _stats([r.max_error_ekf for r in runs]),
        'ekf_improvement_pct':     _stats(ekf_improvement),
    }
