"""Tests for src/core/robot.py — spec §5.4"""
import numpy as np
import pytest

from src.core.robot import Robot, RobotState
from src.core.utils import wrap_angle


# Test 1: Düz çizgi hareketi
def test_straight_line():
    """v=1.0, omega=0, dt=1.0 → x=1.0, y=0.0, theta=0.0"""
    robot = Robot(RobotState(x=0.0, y=0.0, theta=0.0))
    state = robot.step(v=1.0, omega=0.0, dt=1.0)
    assert abs(state.x - 1.0) < 1e-9
    assert abs(state.y - 0.0) < 1e-9
    assert abs(state.theta - 0.0) < 1e-9


# Test 2: Yerinde dönme
def test_spin_in_place():
    """v=0, omega=π/2, dt=1.0 → x=0, y=0, theta=π/2"""
    robot = Robot(RobotState(x=0.0, y=0.0, theta=0.0))
    state = robot.step(v=0.0, omega=np.pi / 2, dt=1.0)
    assert abs(state.x - 0.0) < 1e-9
    assert abs(state.y - 0.0) < 1e-9
    assert abs(state.theta - np.pi / 2) < 1e-9


# Test 3: Daire hareketi (midpoint integration)
def test_arc_midpoint():
    """v=1.0, omega=1.0, dt=1.0, başlangıç (0,0,0)
    Midpoint: theta_mid=0.5 → x≈cos(0.5), y≈sin(0.5), theta=1.0
    """
    robot = Robot(RobotState(x=0.0, y=0.0, theta=0.0))
    state = robot.step(v=1.0, omega=1.0, dt=1.0)
    assert abs(state.theta - 1.0) < 1e-9
    assert abs(state.x - np.cos(0.5)) < 1e-9
    assert abs(state.y - np.sin(0.5)) < 1e-9


# Test 4: Açı sarması
def test_angle_wrap():
    """theta_0=3.0, omega=1.0, dt=1.0 → theta_new = wrap(4.0) ≈ -2.283"""
    robot = Robot(RobotState(x=0.0, y=0.0, theta=3.0))
    state = robot.step(v=0.0, omega=1.0, dt=1.0)
    expected_theta = wrap_angle(4.0)
    assert abs(state.theta - expected_theta) < 1e-9
    assert -np.pi <= state.theta <= np.pi


# predict() saf fonksiyon — orijinal state değişmemeli
def test_predict_pure():
    """predict() çağrısı orijinal state'i mutate etmemeli."""
    original = RobotState(x=1.0, y=2.0, theta=0.5)
    Robot.predict(original, v=1.0, omega=0.5, dt=0.1)
    assert original.x == 1.0
    assert original.y == 2.0
    assert original.theta == 0.5


# RobotState as_array / from_array round-trip
def test_state_array_roundtrip():
    s = RobotState(x=1.5, y=-0.3, theta=0.7)
    arr = s.as_array()
    s2 = RobotState.from_array(arr)
    assert abs(s2.x - s.x) < 1e-12
    assert abs(s2.y - s.y) < 1e-12
    assert abs(s2.theta - s.theta) < 1e-12
