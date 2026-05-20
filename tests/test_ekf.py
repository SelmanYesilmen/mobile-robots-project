"""Tests for src/localization/ekf.py — 10 kapsamlı test (spec §7.2.4)"""
import numpy as np
import pytest

from src.localization.ekf import EKF
from src.localization.dead_reckoning import DeadReckoning
from src.core.robot import Robot, RobotState
from src.sensors.encoder import Encoder
from src.sensors.imu import IMU
from src.core.utils import wrap_angle
from src.config import DT, EKF_P0


# ---------------------------------------------------------------------------
# Yardımcı
# ---------------------------------------------------------------------------

def _rmse(errors):
    return float(np.sqrt(np.mean(np.array(errors) ** 2)))


# ---------------------------------------------------------------------------
# Test 1 — Başlangıç durumu
# ---------------------------------------------------------------------------

def test_ekf_initial_state():
    start = RobotState(x=1.0, y=2.0, theta=0.5)
    ekf = EKF(start)
    assert abs(ekf.x[0] - 1.0) < 1e-12
    assert abs(ekf.x[1] - 2.0) < 1e-12
    assert abs(ekf.x[2] - 0.5) < 1e-12
    assert np.allclose(ekf.P, EKF_P0)


# ---------------------------------------------------------------------------
# Test 2 — Update yok → predict = DR
# ---------------------------------------------------------------------------

def test_ekf_no_observation_matches_dr():
    """Sıfır gürültülü encoder, sadece predict → DR ile birebir eşleşmeli."""
    start = RobotState(x=0.0, y=0.0, theta=0.0)
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))
    dr = DeadReckoning(RobotState(x=0.0, y=0.0, theta=0.0))

    commands = [(0.3, 0.1), (0.5, -0.2), (0.0, 0.8), (0.4, 0.0), (0.2, 0.5)]
    for v, omega in commands:
        ekf.predict(v, omega)
        dr.update(v, omega)

    assert abs(ekf.x[0] - dr.state.x) < 1e-12
    assert abs(ekf.x[1] - dr.state.y) < 1e-12
    assert abs(ekf.x[2] - dr.state.theta) < 1e-12


# ---------------------------------------------------------------------------
# Test 3 — Mükemmel IMU: θ ölçüme yapışmalı
# ---------------------------------------------------------------------------

def test_ekf_perfect_imu_follows_measurement():
    """R = 1e-12 → IMU dominant, θ → sabit ölçüme yaklaşmalı."""
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))
    ekf.R = 1e-12   # IMU'ya tam güven

    z_theta = 0.7
    for _ in range(50):
        ekf.predict(0.2, 0.0)
        ekf.update(z_theta)

    assert abs(ekf.x[2] - z_theta) < 0.01, \
        f"EKF θ={ekf.x[2]:.4f}, beklenen ≈ {z_theta}"


# ---------------------------------------------------------------------------
# Test 4 — Yüksek R: EKF IMU'yu görmezden gelmeli
# ---------------------------------------------------------------------------

def test_ekf_high_R_ignores_imu():
    """R = 1e6 → IMU'ya sıfır ağırlık, EKF ≈ DR."""
    start = RobotState(x=0.0, y=0.0, theta=0.0)
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))
    ekf.R = 1e6     # IMU'ya hiç güvenme
    dr = DeadReckoning(RobotState(x=0.0, y=0.0, theta=0.0))

    rng = np.random.default_rng(0)
    v_cmd, omega_cmd = 0.4, 0.3
    for _ in range(30):
        # EKF: gürültüsüz encoder, rastgele IMU
        ekf.predict(v_cmd, omega_cmd)
        ekf.update(rng.uniform(-np.pi, np.pi))   # gürültülü IMU
        dr.update(v_cmd, omega_cmd)

    # Yüksek R ile EKF, DR'dan çok uzaklaşmamalı
    theta_diff = abs(wrap_angle(ekf.x[2] - dr.state.theta))
    assert theta_diff < 0.05, \
        f"EKF θ={ekf.x[2]:.4f}, DR θ={dr.state.theta:.4f}, fark={theta_diff:.4f}"


# ---------------------------------------------------------------------------
# Test 5 — EKF, DR'dan daha iyi olmalı (≥ %20 iyileşme)
# ---------------------------------------------------------------------------

def test_ekf_improves_over_dr():
    """100 adım: RMSE_EKF < RMSE_DR, iyileşme ≥ %20."""
    rng_enc = np.random.default_rng(42)
    rng_imu = np.random.default_rng(42)

    enc = Encoder(rng_enc)
    imu = IMU(rng_imu)

    robot_true = Robot(RobotState(x=0.0, y=0.0, theta=0.0))
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))
    dr  = DeadReckoning(RobotState(x=0.0, y=0.0, theta=0.0))

    theta_errors_ekf = []
    theta_errors_dr  = []

    v_cmd, omega_cmd = 0.4, 0.3
    for _ in range(100):
        robot_true.step(v_cmd, omega_cmd)
        v_enc, omega_enc = enc.measure(v_cmd, omega_cmd)
        z_imu = imu.measure(robot_true.state)

        ekf.step(v_enc, omega_enc, z_imu)
        dr.update(v_enc, omega_enc)

        theta_errors_ekf.append(wrap_angle(ekf.x[2] - robot_true.state.theta))
        theta_errors_dr.append(wrap_angle(dr.state.theta - robot_true.state.theta))

    rmse_ekf = _rmse(theta_errors_ekf)
    rmse_dr  = _rmse(theta_errors_dr)

    print(f"\n  RMSE_DR={rmse_dr:.6f} rad,  RMSE_EKF={rmse_ekf:.6f} rad")
    improvement = (rmse_dr - rmse_ekf) / rmse_dr * 100
    print(f"  İyileşme: {improvement:.1f}%")

    assert rmse_ekf < rmse_dr, "EKF DR'dan kötü!"
    assert improvement >= 20.0, f"İyileşme {improvement:.1f}% < %20"


# ---------------------------------------------------------------------------
# Test 6 — Kovaryans her zaman pozitif tanımlı
# ---------------------------------------------------------------------------

def test_ekf_covariance_stays_positive_definite():
    """200 adım boyunca P'nin tüm özdeğerleri > -1e-9 olmalı."""
    rng = np.random.default_rng(7)
    enc = Encoder(rng)
    imu = IMU(rng)
    robot_true = Robot(RobotState(x=0.0, y=0.0, theta=0.0))
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))

    for step in range(200):
        robot_true.step(0.4, 0.2)
        v_enc, omega_enc = enc.measure(0.4, 0.2)
        z_imu = imu.measure(robot_true.state)
        ekf.step(v_enc, omega_enc, z_imu)

        eigs = np.linalg.eigvalsh(ekf.P)
        assert eigs.min() > -1e-9, \
            f"Adım {step}: P negatif özdeğer = {eigs.min():.2e}"


# ---------------------------------------------------------------------------
# Test 7 — Kovaryans simetrik
# ---------------------------------------------------------------------------

def test_ekf_covariance_symmetric():
    """100 adım sonra P simetrik olmalı."""
    rng = np.random.default_rng(3)
    enc = Encoder(rng)
    imu = IMU(rng)
    robot_true = Robot(RobotState(x=0.0, y=0.0, theta=0.0))
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))

    for _ in range(100):
        robot_true.step(0.5, 0.1)
        v_enc, omega_enc = enc.measure(0.5, 0.1)
        z_imu = imu.measure(robot_true.state)
        ekf.step(v_enc, omega_enc, z_imu)

    assert np.allclose(ekf.P, ekf.P.T, atol=1e-12), \
        f"P simetrik değil, max asimetri: {np.max(np.abs(ekf.P - ekf.P.T)):.2e}"


# ---------------------------------------------------------------------------
# Test 8 — Açı sarması: state[2] her zaman [-π, π]
# ---------------------------------------------------------------------------

def test_ekf_angle_wrap_in_state():
    """Yüksek ω ile birçok tur → state[2] her zaman [-π, π] içinde."""
    rng = np.random.default_rng(5)
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))

    for _ in range(300):   # ~300 * DT * 2.0 rad/s ≈ 30 rad = ~5 tam tur
        ekf.predict(0.1, 2.0)
        z = rng.uniform(-np.pi, np.pi)
        ekf.update(z)
        assert -np.pi <= ekf.x[2] <= np.pi, \
            f"Açı sınır dışı: {ekf.x[2]:.4f}"


# ---------------------------------------------------------------------------
# Test 9 — İnovasyon açı sarması (wrap_angle kritik)
# ---------------------------------------------------------------------------

def test_ekf_angle_wrap_in_innovation():
    """state[2] = π-0.01, z_imu = -π+0.01 → büyük sıçrama olmamalı (< 0.1 rad)."""
    ekf = EKF(RobotState(x=0.0, y=0.0, theta=0.0))
    # P'yi büyüt ki Kalman kazancı anlamlı olsun
    ekf.P = np.diag([1.0, 1.0, 1.0])

    # Durumu manuel olarak sınıra yakın ayarla
    ekf.x[2] = np.pi - 0.01

    theta_before = ekf.x[2]
    z_imu = -np.pi + 0.01   # Naif innovation ≈ -2π + 0.02 (kötü)
                              # Doğru innovation = wrap(-π+0.01 - (π-0.01)) = wrap(0.02) = 0.02

    ekf.update(z_imu)

    delta_theta = abs(wrap_angle(ekf.x[2] - theta_before))
    assert delta_theta < 0.1, \
        f"Büyük sıçrama: Δθ={delta_theta:.4f} rad (wrap hatası?)"


# ---------------------------------------------------------------------------
# Test 10 — Jacobian tutarlılığı (finite difference)
# ---------------------------------------------------------------------------

def test_ekf_jacobian_consistency():
    """Analitik F, sayısal (finite-difference) Jacobian ile 1e-5 toleransla eşleşmeli."""
    v, omega, dt = 0.4, 0.5, DT
    x0 = np.array([1.0, 2.0, 0.5], dtype=np.float64)

    # Durum geçiş fonksiyonu (aynı mantık predict() ile)
    def f(x_arr):
        theta = x_arr[2]
        theta_mid = theta + omega * dt / 2.0
        return np.array([
            x_arr[0] + v * np.cos(theta_mid) * dt,
            x_arr[1] + v * np.sin(theta_mid) * dt,
            wrap_angle(theta + omega * dt),
        ])

    # Analitik F
    theta_mid = x0[2] + omega * dt / 2.0
    cos_m = np.cos(theta_mid)
    sin_m = np.sin(theta_mid)
    F_analytic = np.array([
        [1.0, 0.0, -v * sin_m * dt],
        [0.0, 1.0,  v * cos_m * dt],
        [0.0, 0.0,  1.0           ],
    ])

    # Sayısal F (merkezi fark)
    eps = 1e-6
    F_numerical = np.zeros((3, 3))
    for j in range(3):
        x_plus  = x0.copy(); x_plus[j]  += eps
        x_minus = x0.copy(); x_minus[j] -= eps
        diff = f(x_plus) - f(x_minus)
        # θ satırı için wrap
        diff[2] = wrap_angle(diff[2])
        F_numerical[:, j] = diff / (2 * eps)

    print("\n  Analitik F:\n", F_analytic)
    print("  Sayısal  F:\n", F_numerical)
    print("  Fark (max):", np.max(np.abs(F_analytic - F_numerical)))

    assert np.allclose(F_analytic, F_numerical, atol=1e-5), \
        f"Jacobian uyuşmuyor!\nAnalitik:\n{F_analytic}\nSayısal:\n{F_numerical}"
