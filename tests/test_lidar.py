"""Tests for src/sensors/lidar.py — spec §6.1"""
import numpy as np
import pytest

from src.sensors.lidar import (
    intersect_ray_circle,
    intersect_ray_segment,
    intersect_ray_rectangle,
    Lidar,
    LidarScan,
)
from src.scenarios.definitions import CircleObstacle, RectangleObstacle
from src.core.robot import RobotState
from src.config import LIDAR_N_RAYS, LIDAR_D_MAX


# ---------------------------------------------------------------------------
# intersect_ray_circle
# ---------------------------------------------------------------------------

def test_circle_frontal_hit():
    """Robot (0,0), daire (5,0,r=1), açı=0 → t ≈ 4.0"""
    t = intersect_ray_circle(0, 0, 0.0, 5, 0, 1.0)
    assert t is not None
    assert abs(t - 4.0) < 1e-9


def test_circle_side_miss():
    """Robot (0,0), daire (5,0,r=1), açı=π/2 (yukarı) → None"""
    t = intersect_ray_circle(0, 0, np.pi / 2, 5, 0, 1.0)
    assert t is None


def test_circle_upward_hit():
    """Robot (0,0), daire (0,5,r=1), açı=π/2 → t ≈ 4.0"""
    t = intersect_ray_circle(0, 0, np.pi / 2, 0, 5, 1.0)
    assert t is not None
    assert abs(t - 4.0) < 1e-9


def test_circle_inside_exit():
    """Robot dairenin içinde: daire (0,0,r=1), açı=0 → t ≈ 1.0 (içerden çıkış)"""
    t = intersect_ray_circle(0, 0, 0.0, 0, 0, 1.0)
    assert t is not None
    assert abs(t - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# intersect_ray_segment
# ---------------------------------------------------------------------------

def test_segment_perpendicular_hit():
    """Yatay segment y=3 arası x∈[0,4], ışın (2,0) yukarı (π/2) → t=3.0"""
    t = intersect_ray_segment(2, 0, np.pi / 2, 0, 3, 4, 3)
    assert t is not None
    assert abs(t - 3.0) < 1e-9


def test_segment_parallel():
    """Işın segment ile paralel → None"""
    # Işın (0,0) → sağa (açı=0), segment de yatay (y=1)
    t = intersect_ray_segment(0, 0, 0.0, 0, 1, 5, 1)
    assert t is None


def test_segment_miss_outside():
    """Işın segment uzantısına değil, dışına gidiyor → None"""
    # Segment x∈[3,5] y=0, ışın (0,0) yukarı → kesişim noktası y=0'da ama ışın yukarı gidiyor
    t = intersect_ray_segment(0, 0, np.pi / 2, 3, 0, 5, 0)
    assert t is None


# ---------------------------------------------------------------------------
# intersect_ray_rectangle
# ---------------------------------------------------------------------------

def test_rectangle_frontal_hit():
    """Robot (0,0), dikdörtgen merkez (5,0) w=2 h=2, açı=0 → t=4.0"""
    t = intersect_ray_rectangle(0, 0, 0.0, 5, 0, 2.0, 2.0)
    assert t is not None
    assert abs(t - 4.0) < 1e-9


def test_rectangle_miss():
    """Işın dikdörtgenden tamamen uzakta → None"""
    # Dikdörtgen (10,10) w=1 h=1, ışın (0,0) sağa (açı=0), y=0'da gidiyor
    t = intersect_ray_rectangle(0, 0, 0.0, 10, 10, 1.0, 1.0)
    assert t is None


# ---------------------------------------------------------------------------
# Lidar.scan
# ---------------------------------------------------------------------------

def test_scan_produces_180_rays():
    """Tek daire engelle scan → 180 ışın döner."""
    rng = np.random.default_rng(42)
    lidar = Lidar(rng)
    pose = RobotState(x=0.0, y=0.0, theta=0.0)
    obstacles = [CircleObstacle(cx=5.0, cy=0.0, r=0.5)]
    scan = lidar.scan(pose, obstacles)
    assert len(scan.angles) == LIDAR_N_RAYS
    assert len(scan.ranges) == LIDAR_N_RAYS
    assert len(scan.is_max_range) == LIDAR_N_RAYS


def test_scan_detects_obstacle():
    """Daire engel önümdeyse merkez ışında d < D_MAX olmalı."""
    rng = np.random.default_rng(0)
    lidar = Lidar(rng)
    pose = RobotState(x=0.0, y=0.0, theta=0.0)
    obstacles = [CircleObstacle(cx=3.0, cy=0.0, r=0.5)]
    scan = lidar.scan(pose, obstacles)
    # Açı 0 olan ışın indeksi: alpha_i = i*2° - 180° → i=90 için alpha=0°
    center_idx = 90
    assert scan.ranges[center_idx] < LIDAR_D_MAX


def test_scan_no_obstacles_is_max_range():
    """Engel yoksa tüm ışınlar menzil dışı (is_max_range=True) olmalı."""
    rng = np.random.default_rng(7)
    lidar = Lidar(rng)
    pose = RobotState(x=0.0, y=0.0, theta=0.0)
    scan = lidar.scan(pose, [])
    # Outlier olasılığı %2, yani ~176 ışın max_range olmalı; hepsi değil ama büyük çoğunluğu
    assert scan.is_max_range.sum() > LIDAR_N_RAYS * 0.9


# ---------------------------------------------------------------------------
# Lidar.filter
# ---------------------------------------------------------------------------

def test_filter_is_pure():
    """filter() orijinal scan'i değiştirmemeli."""
    rng = np.random.default_rng(1)
    lidar = Lidar(rng)
    pose = RobotState(x=0.0, y=0.0, theta=0.0)
    obstacles = [CircleObstacle(cx=3.0, cy=0.0, r=0.5)]
    scan = lidar.scan(pose, obstacles)
    original_ranges = scan.ranges.copy()
    Lidar.filter(scan)
    assert np.allclose(scan.ranges, original_ranges)


def test_filter_returns_lidar_scan():
    """filter() bir LidarScan döndürmeli."""
    rng = np.random.default_rng(2)
    lidar = Lidar(rng)
    pose = RobotState(x=0.0, y=0.0, theta=0.0)
    scan = lidar.scan(pose, [])
    filtered = Lidar.filter(scan)
    assert isinstance(filtered, LidarScan)
    assert len(filtered.ranges) == LIDAR_N_RAYS


# ---------------------------------------------------------------------------
# Obstacle.ray_intersect artık NotImplementedError fırlatmamalı
# ---------------------------------------------------------------------------

def test_circle_obstacle_ray_intersect_works():
    obs = CircleObstacle(cx=5.0, cy=0.0, r=1.0)
    t = obs.ray_intersect(0.0, 0.0, 0.0)
    assert t is not None
    assert abs(t - 4.0) < 1e-9


def test_rectangle_obstacle_ray_intersect_works():
    obs = RectangleObstacle(cx=5.0, cy=0.0, w=2.0, h=2.0)
    t = obs.ray_intersect(0.0, 0.0, 0.0)
    assert t is not None
    assert abs(t - 4.0) < 1e-9
