"""Tüm modüllerin paylaştığı temel yardımcılar."""
import numpy as np
from typing import List, Tuple


def wrap_angle(angle: float) -> float:
    """Açıyı [-π, π] aralığına sar.

    ⚠️ KRİTİK: EKF update'inde, navigasyon hata hesaplarında ve
    metrikler içinde HER YERDE kullanılmalı. Atlanırsa silent bug
    çıkar (örn. robot kendi etrafında deli gibi döner).
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


def world_to_grid(
    x: float, y: float,
    origin: Tuple[float, float],
    resolution: float
) -> Tuple[int, int]:
    """Dünya koordinatını grid indeksine çevir.

    Returns:
        (i, j) — i: x ekseni sütun indeksi, j: y ekseni satır indeksi
        NumPy erişimi: grid[j, i]
    """
    i = int(np.floor((x - origin[0]) / resolution))
    j = int(np.floor((y - origin[1]) / resolution))
    return i, j


def grid_to_world(
    i: int, j: int,
    origin: Tuple[float, float],
    resolution: float
) -> Tuple[float, float]:
    """Grid indeksini dünya koordinatına çevir (hücre merkezi)."""
    x = origin[0] + (i + 0.5) * resolution
    y = origin[1] + (j + 0.5) * resolution
    return x, y


def in_grid_bounds(i: int, j: int, grid_shape: Tuple[int, int]) -> bool:
    """Grid indeksleri sınırlar içinde mi kontrol et.

    Args:
        grid_shape: (height, width) — NumPy konvansiyonu (j_max, i_max)
    """
    return 0 <= i < grid_shape[1] and 0 <= j < grid_shape[0]


def bresenham(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    """Bresenham çizgi algoritması — iki grid hücresi arasındaki yolu döndürür.

    Returns:
        Hücre indekslerinin listesi (başlangıç ve bitiş dahil).

    Notes:
        Tam sayı aritmetiği, çok hızlı.
        Numba @jit ile dekore edilebilir performans gerekirse.
    """
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    x, y = x0, y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy

    return points


def logodds_to_prob(l: np.ndarray) -> np.ndarray:
    """Log-odds → olasılık dönüşümü (vektorize)."""
    return 1.0 - 1.0 / (1.0 + np.exp(l))


def prob_to_logodds(p: np.ndarray) -> np.ndarray:
    """Olasılık → log-odds dönüşümü."""
    p = np.clip(p, 1e-9, 1.0 - 1e-9)  # log(0) önleme
    return np.log(p / (1.0 - p))
