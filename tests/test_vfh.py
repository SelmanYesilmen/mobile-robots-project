"""Tests for src/navigation/vfh.py — spec §9.2."""
import numpy as np
import pytest

from src.navigation.vfh import VFHNavigator
from src.core.robot import RobotState
from src.sensors.lidar import LidarScan
from src.config import (
    VFH_N_SECTORS, VFH_SECTOR_RES, VFH_TAU_LOW, VFH_TAU_HIGH,
    LIDAR_D_MAX, LIDAR_N_RAYS, LIDAR_ANGLE_RES,
    V_MAX, OMEGA_MAX, GOAL_TOLERANCE,
    ROBOT_RADIUS, VFH_SAFETY_MARGIN,
)


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def _nav(goal=(10.0, 0.0)) -> VFHNavigator:
    return VFHNavigator(goal)


def _empty_scan() -> LidarScan:
    """Tüm ışınlar max_range — engel yok."""
    n = LIDAR_N_RAYS
    angles = np.linspace(-np.pi, np.pi, n, endpoint=False)
    return LidarScan(
        angles=angles,
        ranges=np.full(n, LIDAR_D_MAX),
        is_max_range=np.ones(n, dtype=bool),
    )


def _single_obstacle_scan(angle: float, d: float) -> LidarScan:
    """Tek ışında engel; geri kalan max_range."""
    n = LIDAR_N_RAYS
    angles = np.linspace(-np.pi, np.pi, n, endpoint=False)
    ranges = np.full(n, LIDAR_D_MAX)
    is_max = np.ones(n, dtype=bool)
    idx = int(np.argmin(np.abs(angles - angle)))
    ranges[idx] = d
    is_max[idx] = False
    return LidarScan(angles=angles, ranges=ranges, is_max_range=is_max)


def _pose(x=0.0, y=0.0, theta=0.0) -> RobotState:
    return RobotState(x=x, y=y, theta=theta)


# ---------------------------------------------------------------------------
# Test 1 — Hedefe yakınken (0, 0) döner
# ---------------------------------------------------------------------------

def test_vfh_goal_reached_returns_zero():
    """d_goal < GOAL_TOLERANCE → (v, omega) = (0, 0)."""
    goal = (5.0, 5.0)
    nav  = _nav(goal)
    pose = RobotState(x=5.0 + GOAL_TOLERANCE * 0.4, y=5.0, theta=0.0)
    v, omega = nav.compute_command(pose, _empty_scan())
    assert v == 0.0 and omega == 0.0, f"Hedefe çok yakınken (0,0) beklendi: {(v, omega)}"


# ---------------------------------------------------------------------------
# Test 2 — Boş taramada histogram sıfır
# ---------------------------------------------------------------------------

def test_vfh_histogram_empty_scan():
    """Tüm ışınlar is_max=True → H tamamen sıfır."""
    nav  = _nav()
    scan = _empty_scan()
    H    = nav.build_histogram(scan)
    assert np.all(H == 0.0), f"Engel yokken H sıfır olmalı, max={H.max():.4f}"


# ---------------------------------------------------------------------------
# Test 3 — Tek engelde histogram sıfırdan büyük
# ---------------------------------------------------------------------------

def test_vfh_histogram_single_obstacle():
    """angle=0, d=2.0 ışını → k_center=36 civarında H > 0."""
    nav  = _nav()
    scan = _single_obstacle_scan(angle=0.0, d=2.0)
    H    = nav.build_histogram(scan)
    # angle=0 → k_center = int(((0+π)/(2π))*72) = 36
    k_center = int(((0.0 + np.pi) / (2 * np.pi)) * VFH_N_SECTORS) % VFH_N_SECTORS
    assert H[k_center] > 0, f"k_center={k_center}'de H > 0 beklendi: {H[k_center]}"
    assert H.sum() > H[k_center], "Genişleme: çevredeki sektörler de etkilenmeli"


# ---------------------------------------------------------------------------
# Test 4 — Yakın engel daha fazla sektörü kaplıyor
# ---------------------------------------------------------------------------

def test_vfh_obstacle_widening_close():
    """d=0.5 (< r_eff) → gamma = π → tüm sektörler etkilenebilir."""
    nav  = _nav()
    r_eff = ROBOT_RADIUS + VFH_SAFETY_MARGIN
    d_close = r_eff * 0.5          # r_eff içinde
    scan = _single_obstacle_scan(angle=0.0, d=d_close)
    H    = nav.build_histogram(scan)
    # gamma = π → n_aff büyük, birçok sektör > 0
    nonzero = int(np.sum(H > 0))
    assert nonzero > VFH_N_SECTORS // 4, \
        f"Çok yakın engel önemli sayıda sektörü kaplamalı: {nonzero} sektör"


def test_vfh_obstacle_widening_far():
    """d=4.0 → gamma küçük → az sektör etkileniyor."""
    nav  = _nav()
    scan_far   = _single_obstacle_scan(angle=0.0, d=4.0)
    scan_close = _single_obstacle_scan(angle=0.0, d=0.5)
    H_far   = nav.build_histogram(scan_far)
    H_close = nav.build_histogram(scan_close)
    nonzero_far   = int(np.sum(H_far   > 0))
    nonzero_close = int(np.sum(H_close > 0))
    assert nonzero_far < nonzero_close, \
        f"Uzak engel ({nonzero_far}) < Yakın engel ({nonzero_close}) sektör kaplamalı"


# ---------------------------------------------------------------------------
# Test 5 — Histerezis: aradaki değer önceki state'i korur
# ---------------------------------------------------------------------------

def test_vfh_binarize_hysteresis():
    """H değeri (TAU_LOW, TAU_HIGH) arasındaysa H_b_prev korunmalı."""
    nav = _nav()
    mid_val = (VFH_TAU_LOW + VFH_TAU_HIGH) / 2.0
    H = np.full(VFH_N_SECTORS, mid_val)

    # Önce H_b_prev'i 1 yap
    nav.H_b_prev[:] = 1
    H_b = nav.binarize_histogram(H)
    assert np.all(H_b == 1), "Önceki 1, aradaki değer → 1 korunmalı"

    # Önce H_b_prev'i 0 yap
    nav2 = _nav()
    nav2.H_b_prev[:] = 0
    H_b2 = nav2.binarize_histogram(H)
    assert np.all(H_b2 == 0), "Önceki 0, aradaki değer → 0 korunmalı"


# ---------------------------------------------------------------------------
# Test 6 — find_valleys: tümü açık → tek büyük vadi
# ---------------------------------------------------------------------------

def test_vfh_find_valleys_all_open():
    """H_b tümü 0 → [(0, N-1)]."""
    nav  = _nav()
    H_b  = np.zeros(VFH_N_SECTORS, dtype=int)
    vals = nav.find_valleys(H_b)
    assert vals == [(0, VFH_N_SECTORS - 1)], f"Tümü açık → tek vadi beklendi: {vals}"


# ---------------------------------------------------------------------------
# Test 7 — find_valleys: tümü bloke → boş liste
# ---------------------------------------------------------------------------

def test_vfh_find_valleys_all_blocked():
    """H_b tümü 1 → []."""
    nav  = _nav()
    H_b  = np.ones(VFH_N_SECTORS, dtype=int)
    vals = nav.find_valleys(H_b)
    assert vals == [], f"Tümü bloke → boş liste beklendi: {vals}"


# ---------------------------------------------------------------------------
# Test 8 — find_valleys: iki ayrı vadi
# ---------------------------------------------------------------------------

def test_vfh_find_valleys_two_separate():
    """İki ayrı 0-grubu → tam 2 vadi, doğru indeksler."""
    nav  = _nav()
    H_b  = np.ones(VFH_N_SECTORS, dtype=int)
    # Vadi 1: sektörler 5-10
    H_b[5:11] = 0
    # Vadi 2: sektörler 40-55
    H_b[40:56] = 0
    vals = nav.find_valleys(H_b)
    assert len(vals) == 2, f"2 vadi beklendi, {len(vals)} bulundu: {vals}"
    starts = {v[0] for v in vals}
    assert 5 in starts and 40 in starts, f"Vadi başlangıçları 5 ve 40 olmalı: {vals}"


# ---------------------------------------------------------------------------
# Test 9 — Saturasyon
# ---------------------------------------------------------------------------

def test_vfh_velocity_saturation():
    """Her koşulda v ∈ [0, V_MAX], omega ∈ [-OMEGA_MAX, OMEGA_MAX]."""
    nav  = _nav(goal=(18.0, 18.0))
    pose = _pose(x=0.0, y=0.0, theta=0.0)
    scan = _single_obstacle_scan(angle=0.0, d=0.1)
    for _ in range(30):
        v, omega = nav.compute_command(pose, scan)
        assert 0.0 <= v <= V_MAX, f"v={v:.4f} saturasyon ihlali"
        assert -OMEGA_MAX <= omega <= OMEGA_MAX, f"omega={omega:.4f} saturasyon ihlali"


# ---------------------------------------------------------------------------
# Test 10 — Açık alanda hedefe doğru hareket
# ---------------------------------------------------------------------------

def test_vfh_moves_toward_goal():
    """Açık alanda robot hedefe bakınca v > 0 üretmeli."""
    nav  = _nav(goal=(10.0, 0.0))
    pose = _pose(x=0.0, y=0.0, theta=0.0)   # hedefe doğrudan bakıyor
    v, omega = nav.compute_command(pose, _empty_scan())
    assert v > 0, f"Açık alanda hedefe bakınca v > 0 beklendi: {v}"


# ---------------------------------------------------------------------------
# Test 11 — Tam simülasyon: S1 + VFH başarıyla hedefe ulaşmalı
# ---------------------------------------------------------------------------

def test_vfh_full_run_s1_reaches_goal():
    """S1 senaryosu + VFH navigator → pratik başarı.

    Kriterler APF testiyle aynı:
      (a) robot fiziksel olarak hedefe yakın
      (b) EKF tahmini makul
      (c) EKF genel olarak DR'den iyi
    """
    from src.main import run_simulation
    from src.scenarios.definitions import make_scenario_s1

    scenario = make_scenario_s1()
    result   = run_simulation(scenario, navigator='VFH', seed=42, enable_mapping=False)

    assert not result['collision'], "Çarpışma olmamalı"

    goal_dist_true = result['goal_distance_true']
    assert goal_dist_true < 0.7, \
        f"Robot fiziksel olarak hedefe varamadı: d_true={goal_dist_true:.3f}m > 0.7m"

    goal_dist_ekf = result['goal_distance_ekf']
    assert goal_dist_ekf < 1.5, \
        f"EKF tahmini çok kayık: d_ekf={goal_dist_ekf:.3f}m > 1.5m"

    T = result['true_states']
    D = result['dr_states']
    E = result['ekf_states']
    if len(T) > 10:
        rmse_dr  = float(np.sqrt(np.mean(
            (T[:, 0] - D[:, 0])**2 + (T[:, 1] - D[:, 1])**2
        )))
        rmse_ekf = float(np.sqrt(np.mean(
            (T[:, 0] - E[:, 0])**2 + (T[:, 1] - E[:, 1])**2
        )))
        assert rmse_ekf < rmse_dr, \
            f"EKF DR'den iyi olmalı: RMSE_EKF={rmse_ekf:.4f} >= RMSE_DR={rmse_dr:.4f}"

    if result['success']:
        assert result['time_to_goal'] < 120.0, \
            f"Çok yavaş: {result['time_to_goal']:.1f}s"
