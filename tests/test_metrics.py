"""Tests for src/analysis/metrics.py — Spec §11."""
import numpy as np
import pytest

from src.analysis.metrics import (
    compute_position_error,
    compute_theta_error,
    rmse,
    mae,
    compute_path_length,
    compute_min_obstacle_distance,
    aggregate_monte_carlo,
    RunMetrics,
)
from src.scenarios.definitions import CircleObstacle, RectangleObstacle


# ---------------------------------------------------------------------------
# Test 1 — RMSE
# ---------------------------------------------------------------------------

def test_rmse_basic():
    """RMSE: [3, 4] → 5/√2 ≈ 3.536."""
    vals = [3.0, 4.0]
    expected = float(np.sqrt((9.0 + 16.0) / 2.0))
    assert abs(rmse(vals) - expected) < 1e-9


def test_rmse_all_zero():
    assert rmse([0.0, 0.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# Test 2 — MAE
# ---------------------------------------------------------------------------

def test_mae_basic():
    """MAE: [-2, 3, -1] → 2.0."""
    assert abs(mae([-2.0, 3.0, -1.0]) - 2.0) < 1e-9


# ---------------------------------------------------------------------------
# Test 3 — Pozisyon hatası
# ---------------------------------------------------------------------------

def test_position_error():
    """3-4-5 üçgeni: poz (0,0) vs (3,4) → 5.0."""
    err = compute_position_error((0.0, 0.0, 0.0), (3.0, 4.0, 0.0))
    assert abs(err - 5.0) < 1e-9


# ---------------------------------------------------------------------------
# Test 4 — Açı sarma
# ---------------------------------------------------------------------------

def test_theta_error_wrap():
    """π ve -π birbirine çok yakın: hata < 0.01 rad."""
    err = compute_theta_error(np.pi - 0.001, -np.pi + 0.001)
    assert err < 0.01, f"Açı sarma hatası: {err:.4f} rad"


def test_theta_error_opposite():
    """0 ve π: tam zıt → hata = π."""
    err = compute_theta_error(0.0, np.pi)
    assert abs(err - np.pi) < 1e-9


# ---------------------------------------------------------------------------
# Test 5 — Yol uzunluğu
# ---------------------------------------------------------------------------

def test_path_length_straight():
    """Düz yol: (0,0)→(3,0)→(6,0) → 6.0 m."""
    pts = np.array([[0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [6.0, 0.0, 0.0]])
    assert abs(compute_path_length(pts) - 6.0) < 1e-9


def test_path_length_single_point():
    """Tek nokta → 0.0 m."""
    assert compute_path_length([[1.0, 2.0, 0.0]]) == 0.0


# ---------------------------------------------------------------------------
# Test 6 — aggregate_monte_carlo
# ---------------------------------------------------------------------------

def _dummy_run(success: bool, t: float, rmse_dr: float, rmse_ekf: float) -> RunMetrics:
    return RunMetrics(
        success=success, collision=False,
        time_to_goal=t, path_length=10.0,
        min_obstacle_distance=1.0, rms_omega=0.1,
        rmse_pos_dr=rmse_dr, rmse_pos_ekf=rmse_ekf,
        mae_pos_dr=rmse_dr * 0.8, mae_pos_ekf=rmse_ekf * 0.8,
        rmse_theta_dr=0.05, rmse_theta_ekf=0.03,
        max_error_dr=rmse_dr * 2, max_error_ekf=rmse_ekf * 2,
    )


def test_aggregate_success_rate():
    """3 koşturma, 2 başarılı → success_rate = 2/3."""
    runs = [
        _dummy_run(True,  50.0, 0.2, 0.1),
        _dummy_run(True,  60.0, 0.3, 0.15),
        _dummy_run(False, 120.0, 0.4, 0.2),
    ]
    agg = aggregate_monte_carlo(runs)
    assert agg['n_runs'] == 3
    assert agg['n_success'] == 2
    assert abs(agg['success_rate'] - 2.0 / 3.0) < 1e-9


def test_aggregate_ekf_improvement():
    """EKF iyileşme: dr=0.2, ekf=0.1 → %50 iyileşme."""
    runs = [_dummy_run(True, 60.0, 0.2, 0.1)]
    agg = aggregate_monte_carlo(runs)
    assert abs(agg['ekf_improvement_pct']['mean'] - 50.0) < 1e-6


def test_aggregate_empty():
    """Boş liste → boş dict."""
    assert aggregate_monte_carlo([]) == {}
