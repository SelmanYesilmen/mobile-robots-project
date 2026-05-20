"""Tests for src/localization/dead_reckoning.py — spec §7.1"""
import numpy as np
import pytest

from src.localization.dead_reckoning import DeadReckoning
from src.core.robot import Robot, RobotState
from src.sensors.encoder import Encoder
from src.config import DT


# ---------------------------------------------------------------------------
# Test 1: Sıfır gürültülü encoder → DR ground truth ile birebir eşleşmeli
# ---------------------------------------------------------------------------

def test_dr_zero_noise_matches_truth():
    """Gürültüsüz encoder ile DR, gerçek robot ile aynı durumu takip etmeli."""
    start = RobotState(x=0.0, y=0.0, theta=0.0)
    dr = DeadReckoning(RobotState(x=0.0, y=0.0, theta=0.0))
    robot_true = Robot(RobotState(x=0.0, y=0.0, theta=0.0))

    commands = [(0.3, 0.1), (0.5, -0.2), (0.0, 0.8), (0.4, 0.0), (0.2, 0.5)]
    for v_cmd, omega_cmd in commands:
        robot_true.step(v_cmd, omega_cmd)   # ground truth
        dr.update(v_cmd, omega_cmd)          # DR (gürültü yok = komut doğrudan verildi)

    assert abs(dr.state.x     - robot_true.state.x)     < 1e-12
    assert abs(dr.state.y     - robot_true.state.y)     < 1e-12
    assert abs(dr.state.theta - robot_true.state.theta) < 1e-12


# ---------------------------------------------------------------------------
# Test 2: Gürültülü encoder → drift birikir, truth ile ayrışır
# ---------------------------------------------------------------------------

def test_dr_drifts_with_noise():
    """100 adım sonra gürültülü DR, ground truth'tan ayrışmalı (drift > 0.01 m)."""
    rng = np.random.default_rng(42)
    enc = Encoder(rng)

    dr = DeadReckoning(RobotState(x=0.0, y=0.0, theta=0.0))
    robot_true = Robot(RobotState(x=0.0, y=0.0, theta=0.0))

    v_cmd, omega_cmd = 0.5, 0.2
    for _ in range(100):
        robot_true.step(v_cmd, omega_cmd)
        v_enc, omega_enc = enc.measure(v_cmd, omega_cmd)
        dr.update(v_enc, omega_enc)

    pos_error = np.hypot(
        dr.state.x - robot_true.state.x,
        dr.state.y - robot_true.state.y,
    )
    assert pos_error > 0.01, f"Drift bekleniyordu, ama hata yalnızca {pos_error:.4f} m"


# ---------------------------------------------------------------------------
# Test 3: Düz çizgi — sıfır gürültü, deterministik sonuç
# ---------------------------------------------------------------------------

def test_dr_straight_line():
    """v=0.5, omega=0, 1 adım → x ≈ 0.5*DT (sıfır gürültü)."""
    dr = DeadReckoning(RobotState(x=0.0, y=0.0, theta=0.0))
    dr.update(v_enc=0.5, omega_enc=0.0)

    expected_x = 0.5 * DT   # midpoint ile aynı (omega=0 → theta_mid=0)
    assert abs(dr.state.x - expected_x) < 1e-12
    assert abs(dr.state.y - 0.0)        < 1e-12
    assert abs(dr.state.theta - 0.0)    < 1e-12


# ---------------------------------------------------------------------------
# Test 4: Başlangıç durumu korunmalı
# ---------------------------------------------------------------------------

def test_dr_initial_state_preserved():
    """DeadReckoning(start) → state başlangıçta tam olarak start olmalı."""
    start = RobotState(x=1.0, y=2.0, theta=np.pi / 4)
    dr = DeadReckoning(start)

    assert dr.state.x     == 1.0
    assert dr.state.y     == 2.0
    assert dr.state.theta == np.pi / 4
