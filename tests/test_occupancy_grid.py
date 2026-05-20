"""Tests for src/mapping/occupancy_grid.py — spec §8."""
import numpy as np
import pytest

from src.mapping.occupancy_grid import OccupancyGrid
from src.sensors.lidar import LidarScan
from src.core.robot import RobotState
from src.config import L_0, L_OCC, L_FREE, L_MIN, L_MAX, GRID_RESOLUTION
from src.core.utils import logodds_to_prob


# ---------------------------------------------------------------------------
# Yardımcı: tek ışınlık sahte LidarScan
# ---------------------------------------------------------------------------

def _single_ray_scan(angle: float, d: float, is_max: bool) -> LidarScan:
    return LidarScan(
        angles=np.array([angle]),
        ranges=np.array([d]),
        is_max_range=np.array([is_max]),
    )


# ---------------------------------------------------------------------------
# Test 1 — Başlangıç durumu
# ---------------------------------------------------------------------------

def test_grid_initialization():
    """20x20 m, 0.1 m/hücre → shape (200, 200), tümü L_0, tümü P≈0.5."""
    grid = OccupancyGrid(world_size=(20.0, 20.0))

    assert grid.grid.shape == (200, 200), f"Yanlış shape: {grid.grid.shape}"
    assert grid.grid.dtype == np.float64
    assert np.all(grid.grid == L_0), "Başlangıçta tüm hücreler L_0 olmalı"

    prob = grid.get_probability_map()
    assert np.allclose(prob, 0.5), "Başlangıçta tüm P ≈ 0.5 olmalı"


# ---------------------------------------------------------------------------
# Test 2 — Tek ışın, engel gözlemi
# ---------------------------------------------------------------------------

def test_update_single_ray_obstacle():
    """Robot (5,5,0), ışın açı=0, d=2.0 → serbest yol + son hücre engel."""
    g = OccupancyGrid()
    pose = RobotState(x=5.0, y=5.0, theta=0.0)
    scan = _single_ray_scan(angle=0.0, d=2.0, is_max=False)
    g.update(pose, scan)

    # Robot grid indeksi: i=50, j=50
    # Endpoint: x=7.0, y=5.0 → i=70, j=50
    # Serbest hücreler: grid[50, 50..69]
    # Engel hücresi: grid[50, 70]

    # Serbest hücreler L_FREE < 0 almış olmalı
    for i in range(50, 70):
        assert g.grid[50, i] < 0, \
            f"grid[50,{i}] serbest olmali: {g.grid[50,i]:.3f}"

    # Engel hücresi L_OCC > 0 almış olmalı
    assert g.grid[50, 70] > 0, \
        f"grid[50,70] engel olmali: {g.grid[50,70]:.3f}"

    # Dokunulmayan bölge hâlâ L_0
    assert g.grid[50, 71] == L_0, \
        f"grid[50,71] dokunulmamali: {g.grid[50,71]:.3f}"


# ---------------------------------------------------------------------------
# Test 3 — Menzil dışı ışın (is_max_range)
# ---------------------------------------------------------------------------

def test_update_max_range_ray():
    """is_max_range=True → son hücre de L_FREE, engel işaretlenmemeli."""
    g = OccupancyGrid()
    pose = RobotState(x=5.0, y=5.0, theta=0.0)
    scan = _single_ray_scan(angle=0.0, d=2.0, is_max=True)
    g.update(pose, scan)

    # Son hücre de serbest (is_max)
    assert g.grid[50, 70] <= 0, \
        f"Menzil disi isinda son hucre engel olmamali: {g.grid[50,70]:.3f}"

    # İlk serbest hücreler de negatif
    assert g.grid[50, 50] < 0


# ---------------------------------------------------------------------------
# Test 4 — Doyma: L_MAX aşılmamalı
# ---------------------------------------------------------------------------

def test_saturation_l_max():
    """Aynı engel 100 kez görülse de grid L_MAX'i geçmemeli."""
    g = OccupancyGrid()
    pose = RobotState(x=5.0, y=5.0, theta=0.0)
    scan = _single_ray_scan(angle=0.0, d=2.0, is_max=False)

    for _ in range(100):
        g.update(pose, scan)

    assert g.grid.max() <= L_MAX + 1e-12, \
        f"L_MAX asimi: {g.grid.max():.3f} > {L_MAX}"


# ---------------------------------------------------------------------------
# Test 5 — Doyma: L_MIN'in altına inilmemeli
# ---------------------------------------------------------------------------

def test_saturation_l_min():
    """Aynı boş alandan 100 kez geçilse de grid L_MIN'in altına inmemeli."""
    g = OccupancyGrid()
    pose = RobotState(x=5.0, y=5.0, theta=0.0)
    # Menzil dışı ışın → tüm hücreler L_FREE alır
    scan = _single_ray_scan(angle=0.0, d=2.0, is_max=True)

    for _ in range(100):
        g.update(pose, scan)

    assert g.grid.min() >= L_MIN - 1e-12, \
        f"L_MIN altina inildi: {g.grid.min():.3f} < {L_MIN}"


# ---------------------------------------------------------------------------
# Test 6 — Olasılık haritası dönüşümü
# ---------------------------------------------------------------------------

def test_probability_map_conversion():
    """L_OCC → P > 0.5, L_FREE → P < 0.5, L_0 → P ≈ 0.5."""
    g = OccupancyGrid()

    # Manuel grid değerleri
    g.grid[10, 10] = L_OCC   # engel
    g.grid[20, 20] = L_FREE  # boş
    g.grid[30, 30] = L_0     # belirsiz

    prob = g.get_probability_map()
    assert prob[10, 10] > 0.5, f"L_OCC → P={prob[10,10]:.3f} > 0.5 olmali"
    assert prob[20, 20] < 0.5, f"L_FREE → P={prob[20,20]:.3f} < 0.5 olmali"
    assert abs(prob[30, 30] - 0.5) < 1e-6, \
        f"L_0 → P={prob[30,30]:.4f} ≈ 0.5 olmali"


# ---------------------------------------------------------------------------
# Test 7 — Sınır dışı ışınlarda crash olmamalı
# ---------------------------------------------------------------------------

def test_out_of_bounds_safe():
    """Robot grid kenarına yakınken ışınlar dışarı çıkabilir — crash olmamalı."""
    g = OccupancyGrid()
    pose = RobotState(x=0.05, y=0.05, theta=0.0)

    # 360°'lik tarama — birçok ışın grid dışına çıkar
    n = 36
    angles = np.linspace(-np.pi, np.pi, n, endpoint=False)
    scan = LidarScan(
        angles=angles,
        ranges=np.full(n, 5.0),
        is_max_range=np.zeros(n, dtype=bool),
    )

    try:
        g.update(pose, scan)
    except Exception as e:
        pytest.fail(f"Sinir disi isimlarda update crash etti: {e}")


# ---------------------------------------------------------------------------
# Test 8 — grid[j, i] konvansiyonu (NumPy satır=y, sütun=x)
# ---------------------------------------------------------------------------

def test_grid_index_convention():
    """Engel (7.0, 5.0)'da → grid[50, 70] engel, grid[70, 50] değil."""
    g = OccupancyGrid()
    pose = RobotState(x=5.0, y=5.0, theta=0.0)
    scan = _single_ray_scan(angle=0.0, d=2.0, is_max=False)
    g.update(pose, scan)

    # Doğru erişim: grid[j, i] = grid[y_idx, x_idx]
    # Endpoint (7.0, 5.0) → i=70 (x), j=50 (y) → grid[50, 70]
    correct = g.grid[50, 70]   # doğru: L_OCC bölgesi
    transposed = g.grid[70, 50]  # yanlış transpoze

    assert correct > 0, f"Dogru indeks grid[50,70] engel olmali: {correct:.3f}"
    assert transposed == L_0, \
        f"Transpoze indeks grid[70,50] dokunulmamali: {transposed:.3f}"


# ---------------------------------------------------------------------------
# Test 9 — get_explored_ratio artar
# ---------------------------------------------------------------------------

def test_explored_ratio_increases():
    """Birden fazla güncelleme sonrası keşif oranı artmalı."""
    g = OccupancyGrid()
    ratio_before = g.get_explored_ratio()
    assert ratio_before == 0.0, "Başlangıçta keşif sıfır olmalı"

    pose = RobotState(x=10.0, y=10.0, theta=0.0)
    n = 180
    angles = np.linspace(-np.pi, np.pi, n, endpoint=False)
    scan = LidarScan(
        angles=angles,
        ranges=np.full(n, 3.0),
        is_max_range=np.zeros(n, dtype=bool),
    )
    g.update(pose, scan)

    ratio_after = g.get_explored_ratio()
    assert ratio_after > ratio_before, \
        f"Keşif oranı artmali: {ratio_before:.4f} → {ratio_after:.4f}"
