"""Engel ve senaryo veri yapıları."""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Obstacle:
    """Engelin temel sınıfı. Alt sınıflar ray_intersect implement etmeli."""

    def ray_intersect(self, ox: float, oy: float, phi: float) -> Optional[float]:
        """Işın-engel kesişim mesafesini döndür. Kesişim yoksa None.

        Args:
            ox, oy: Işın başlangıç noktası (dünya çerçevesi) [m]
            phi:    Işın açısı (dünya çerçevesi) [rad]

        Returns:
            Mesafe t [m] ya da None.
        """
        raise NotImplementedError


@dataclass
class CircleObstacle(Obstacle):
    """Dairesel engel."""
    cx: float
    cy: float
    r: float

    def ray_intersect(self, ox: float, oy: float, phi: float) -> Optional[float]:
        from src.sensors.lidar import intersect_ray_circle  # circular import önleme
        return intersect_ray_circle(ox, oy, phi, self.cx, self.cy, self.r)


@dataclass
class RectangleObstacle(Obstacle):
    """Eksen-hizalı dikdörtgen engel."""
    cx: float
    cy: float
    w: float
    h: float

    def ray_intersect(self, ox: float, oy: float, phi: float) -> Optional[float]:
        from src.sensors.lidar import intersect_ray_rectangle  # circular import önleme
        return intersect_ray_rectangle(ox, oy, phi, self.cx, self.cy, self.w, self.h)


@dataclass
class Scenario:
    """Bir simülasyon senaryosunu tanımlar."""
    name: str
    world_size: Tuple[float, float]
    start: Tuple[float, float, float]   # x, y, theta
    goal: Tuple[float, float]
    obstacles: List[Obstacle]
    max_time: float = 60.0
    goal_tolerance: float = 0.3


# ---------------------------------------------------------------------------
# Senaryo fabrikaları
# ---------------------------------------------------------------------------

def make_scenario_s1() -> 'Scenario':
    """S1: Standart depo (10 engel, karışık geometri). Spec §10.2."""
    obstacles = [
        CircleObstacle(6, 5, 0.5),
        CircleObstacle(10, 7, 0.6),
        RectangleObstacle(4, 10, 1.5, 0.8),
        RectangleObstacle(12, 12, 1.0, 1.2),
        CircleObstacle(8, 14, 0.7),
        CircleObstacle(15, 6, 0.5),
        RectangleObstacle(14, 15, 0.8, 1.5),
        CircleObstacle(5, 15, 0.6),
        RectangleObstacle(11, 4, 1.0, 0.6),
        CircleObstacle(16, 11, 0.5),
    ]
    return Scenario(
        name="S1_warehouse",
        world_size=(20.0, 20.0),
        start=(2.0, 2.0, np.pi / 4),
        goal=(18.0, 18.0),
        obstacles=obstacles,
        max_time=120.0,   # APF navigatörü ~67s'de hedefe ulaşır
    )


def make_scenario_s2() -> 'Scenario':
    """S2: Dar Geçit (4 dikdörtgen duvar + 6 daire). Spec §10.2."""
    obstacles = [
        RectangleObstacle(8,  6,  4.0, 3.0),   # Alt sol duvar
        RectangleObstacle(8,  14, 4.0, 3.0),   # Üst sol duvar
        RectangleObstacle(14, 4,  1.0, 4.0),   # Alt sağ
        RectangleObstacle(14, 16, 1.0, 4.0),   # Üst sağ
        CircleObstacle(6,  12, 0.4),
        CircleObstacle(6,  8,  0.4),
        CircleObstacle(11, 9.5, 0.4),
        CircleObstacle(11, 10.5, 0.4),
        CircleObstacle(16, 8,  0.4),
        CircleObstacle(16, 12, 0.4),
    ]
    return Scenario(
        name="S2_narrow_corridor",
        world_size=(20.0, 20.0),
        start=(2.0, 10.0, 0.0),
        goal=(18.0, 10.0),
        obstacles=obstacles,
        max_time=120.0,
    )


def make_scenario_s3() -> 'Scenario':
    """S3: U-Tuzak (U şekli + 7 ek engel). Spec §10.2."""
    obstacles = [
        RectangleObstacle(10, 8,  0.5, 6.0),   # U sol kol  x=9.75-10.25, y=5-11
        RectangleObstacle(12, 8,  0.5, 6.0),   # U sağ kol  x=11.75-12.25, y=5-11
        RectangleObstacle(11, 11, 2.5, 0.5),   # U dibi     y=10.75-11.25
        CircleObstacle(5,  10, 0.5),
        CircleObstacle(15, 10, 0.5),
        RectangleObstacle(7,  15, 1.5, 0.8),
        RectangleObstacle(14, 15, 1.5, 0.8),
        CircleObstacle(10, 17, 0.6),
        CircleObstacle(4,  6,  0.5),
        CircleObstacle(16, 6,  0.5),
    ]
    return Scenario(
        name="S3_u_trap",
        world_size=(20.0, 20.0),
        start=(11.0, 3.0, np.pi / 2),   # U ağzının altında (y=3→5 arası serbest)
        goal=(11.0, 14.0),              # U dibinin (y=11) üstünde
        obstacles=obstacles,
        max_time=120.0,
    )


ALL_SCENARIOS = {
    "S1": make_scenario_s1,
    "S2": make_scenario_s2,
    "S3": make_scenario_s3,
}
