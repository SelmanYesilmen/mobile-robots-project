"""Tests for src/main.py — run_simulation() entegrasyon testleri."""
import numpy as np
import pytest

from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s1


# ---------------------------------------------------------------------------
# Test 1 — Temel koşturma: exception fırlatmamalı, shape doğru olmalı
# ---------------------------------------------------------------------------

def test_main_runs_s1():
    """run_simulation(S1, dummy, seed=42) hata vermeden çalışmalı."""
    result = run_simulation(make_scenario_s1(), navigator='dummy', seed=42)

    assert isinstance(result, dict)
    assert 'success' in result and 'true_states' in result

    T = result['true_states']
    assert T.ndim == 2 and T.shape[1] == 3, f"true_states shape: {T.shape}"
    assert result['ekf_states'].shape[0] > 0, "EKF kaydi bos"
    assert result['dr_states'].shape == T.shape
    assert result['ekf_states'].shape == T.shape
    assert result['commands'].shape == (T.shape[0], 2)
    assert len(result['times']) == T.shape[0]


# ---------------------------------------------------------------------------
# Test 2 — Robot hareket ediyor (5 saniye sonra)
# ---------------------------------------------------------------------------

def test_main_robot_moves():
    """5 saniye (50 adim) sonra robot ilerlemiş, x artmis olmali."""
    result = run_simulation(make_scenario_s1(), navigator='dummy', seed=42)
    T = result['true_states']

    assert T.shape[0] >= 50, "50 adimdan az veri uretildi"

    x_start  = T[0, 0]
    x_at_5s  = T[49, 0]
    x_change = x_at_5s - x_start

    # theta=pi/4 ile duz hareket: x artmali
    assert x_change > 0.1, f"x yeterince artmadi: {x_change:.4f} m"

    # omega=0 → y degisimi x degisimine esit olmali (theta=pi/4)
    y_change = T[49, 1] - T[0, 1]
    assert abs(x_change - y_change) < 1e-6, \
        f"Duz hareket beklentisi bozuldu: x={x_change:.4f}, y={y_change:.4f}"


# ---------------------------------------------------------------------------
# Test 3 — DR 10 saniye sonra drift birikiyor
# ---------------------------------------------------------------------------

def test_main_dr_diverges_from_truth():
    """10 saniye (100 adim) sonra DR pozisyon hatasi > 0.05 m olmali."""
    result = run_simulation(make_scenario_s1(), navigator='dummy', seed=42)
    T = result['true_states']
    D = result['dr_states']

    assert T.shape[0] >= 101, "101 adimdan az veri uretildi"

    idx = 100  # times[100] = 10.0s (adim=100, DT=0.1)
    pos_err = float(np.hypot(D[idx, 0] - T[idx, 0], D[idx, 1] - T[idx, 1]))
    assert pos_err > 0.05, \
        f"DR drift bekleniyor ama hata cok kucuk: {pos_err:.5f} m"


# ---------------------------------------------------------------------------
# Test 4 — EKF, DR'dan daha iyi (pozisyon RMSE)
# ---------------------------------------------------------------------------

def test_main_ekf_better_than_dr():
    """Tam kostu: RMSE_pos_EKF < RMSE_pos_DR, iyilesme >= %10."""
    result = run_simulation(make_scenario_s1(), navigator='dummy', seed=42)
    T = result['true_states']
    D = result['dr_states']
    E = result['ekf_states']

    pos_err_dr  = np.hypot(D[:, 0] - T[:, 0], D[:, 1] - T[:, 1])
    pos_err_ekf = np.hypot(E[:, 0] - T[:, 0], E[:, 1] - T[:, 1])

    rmse_dr  = float(np.sqrt(np.mean(pos_err_dr ** 2)))
    rmse_ekf = float(np.sqrt(np.mean(pos_err_ekf ** 2)))
    improvement = (rmse_dr - rmse_ekf) / rmse_dr * 100

    print(f"\n  RMSE_DR={rmse_dr:.5f} m,  RMSE_EKF={rmse_ekf:.5f} m,  "
          f"Iyilesme={improvement:.1f}%")

    assert rmse_ekf < rmse_dr, \
        f"EKF DR'dan kotü! RMSE_EKF={rmse_ekf:.5f}, RMSE_DR={rmse_dr:.5f}"
    assert improvement >= 10.0, \
        f"Iyilesme {improvement:.1f}% < beklenen %10"


# ---------------------------------------------------------------------------
# Test 5 — Seed tekrarlanabilirliği
# ---------------------------------------------------------------------------

def test_main_seed_reproducibility():
    """Ayni seed iki kostu -> birebir ayni sonuc."""
    r1 = run_simulation(make_scenario_s1(), navigator='dummy', seed=42)
    r2 = run_simulation(make_scenario_s1(), navigator='dummy', seed=42)

    assert np.array_equal(r1['true_states'], r2['true_states']), \
        "true_states deterministik degil"
    assert np.array_equal(r1['dr_states'], r2['dr_states']), \
        "dr_states deterministik degil"
    assert np.array_equal(r1['ekf_states'], r2['ekf_states']), \
        "ekf_states deterministik degil"
    assert np.array_equal(r1['times'], r2['times']), \
        "times deterministik degil"
