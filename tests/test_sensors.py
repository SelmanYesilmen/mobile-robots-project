"""Tests for IMU (§6.2) and Encoder (§6.3) — tests/test_sensors.py"""
import numpy as np
import pytest

from src.sensors.imu import IMU
from src.sensors.encoder import Encoder
from src.core.robot import RobotState
from src.config import IMU_SIGMA_THETA, ENCODER_SIGMA_V, ENCODER_SIGMA_OMEGA


# ---------------------------------------------------------------------------
# Sıfır-gürültü sahte RNG: normal() → 0, diğer metodlar dokunulmaz
# ---------------------------------------------------------------------------

class _ZeroNoiseRng:
    """Her zaman 0 döndüren sahte RNG — saf fonksiyon testleri için."""
    def normal(self, loc=0.0, scale=1.0):
        return 0.0

    def random(self):
        return 0.0

    def uniform(self, low, high):
        return (low + high) / 2.0


# ===========================================================================
# IMU testleri
# ===========================================================================

def test_imu_zero_noise_equals_true_theta():
    """Gürültü sıfırken ölçüm ground truth θ'ya eşit olmalı."""
    imu = IMU(_ZeroNoiseRng())
    for theta in [0.0, 0.5, -1.2, np.pi / 3]:
        pose = RobotState(x=0.0, y=0.0, theta=theta)
        assert abs(imu.measure(pose) - theta) < 1e-12


def test_imu_output_in_range():
    """Çıktı her zaman [-π, π] aralığında olmalı."""
    rng = np.random.default_rng(42)
    imu = IMU(rng)
    for theta in np.linspace(-np.pi, np.pi, 50):
        pose = RobotState(x=0.0, y=0.0, theta=theta)
        z = imu.measure(pose)
        assert -np.pi <= z <= np.pi, f"Kapsam dışı: {z} (theta={theta})"


def test_imu_angle_wrap_near_pi():
    """θ_true = π - ε, gürültü onu π'nin ötesine itebilir → sarılmalı."""
    rng = np.random.default_rng(0)
    imu = IMU(rng)
    pose = RobotState(x=0.0, y=0.0, theta=np.pi - 0.01)
    for _ in range(200):
        z = imu.measure(pose)
        assert -np.pi <= z <= np.pi


def test_imu_reproducibility():
    """Aynı seed → aynı ölçüm dizisi."""
    pose = RobotState(x=1.0, y=2.0, theta=0.7)
    imu_a = IMU(np.random.default_rng(99))
    imu_b = IMU(np.random.default_rng(99))
    for _ in range(10):
        assert imu_a.measure(pose) == imu_b.measure(pose)


# ===========================================================================
# Encoder testleri
# ===========================================================================

def test_encoder_zero_noise_equals_true():
    """Gürültü sıfırken ölçüm komuta eşit olmalı."""
    enc = Encoder(_ZeroNoiseRng())
    v_m, om_m = enc.measure(0.3, 1.1)
    assert abs(v_m - 0.3) < 1e-12
    assert abs(om_m - 1.1) < 1e-12


def test_encoder_statistical_mean_and_std():
    """1000 ölçümün ortalaması ≈ gerçek, std ≈ sigma (tolerans: 3σ/√N)."""
    rng = np.random.default_rng(123)
    enc = Encoder(rng)
    v_true, om_true = 0.4, 0.8
    n = 1000
    vs = np.array([enc.measure(v_true, om_true)[0] for _ in range(n)])
    oms = np.array([enc.measure(v_true, om_true)[1] for _ in range(n)])

    tol_v = 3 * ENCODER_SIGMA_V / np.sqrt(n)
    tol_om = 3 * ENCODER_SIGMA_OMEGA / np.sqrt(n)

    assert abs(vs.mean() - v_true) < tol_v, f"v ortalama sapması büyük: {vs.mean()}"
    assert abs(vs.std() - ENCODER_SIGMA_V) < 0.01, f"v std yanlış: {vs.std()}"
    assert abs(oms.mean() - om_true) < tol_om, f"ω ortalama sapması büyük: {oms.mean()}"
    assert abs(oms.std() - ENCODER_SIGMA_OMEGA) < 0.01, f"ω std yanlış: {oms.std()}"


def test_encoder_reproducibility():
    """Aynı seed → aynı (v, ω) dizisi."""
    enc_a = Encoder(np.random.default_rng(7))
    enc_b = Encoder(np.random.default_rng(7))
    for _ in range(10):
        a = enc_a.measure(0.5, 0.3)
        b = enc_b.measure(0.5, 0.3)
        assert a == b


def test_encoder_returns_tuple():
    """measure() (float, float) döndürmeli."""
    enc = Encoder(np.random.default_rng(1))
    result = enc.measure(0.0, 0.0)
    assert isinstance(result, tuple) and len(result) == 2
