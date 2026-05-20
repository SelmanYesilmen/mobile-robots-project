"""Senaryo doğrulama araçları. Spec §10.3."""
import numpy as np
from typing import Tuple

from src.scenarios.definitions import Scenario, CircleObstacle, RectangleObstacle


def point_in_obstacle(point: Tuple[float, float], obs) -> bool:
    """Verilen nokta engelin içinde mi?

    CircleObstacle  → Öklid mesafesi < r
    RectangleObstacle → AABB (eksen-hizalı) kontrol
    """
    px, py = point
    if isinstance(obs, CircleObstacle):
        return float(np.hypot(px - obs.cx, py - obs.cy)) < obs.r
    if isinstance(obs, RectangleObstacle):
        return (abs(px - obs.cx) < obs.w / 2.0 and
                abs(py - obs.cy) < obs.h / 2.0)
    return False


def validate_scenario(scenario: Scenario) -> None:
    """Senaryo geçerliliğini doğrula. Hata varsa AssertionError fırlatır.

    Kontroller (Spec §10.3):
      1. En az 10 engel
      2. Başlangıç hiçbir engelin içinde değil
      3. Hedef hiçbir engelin içinde değil
      4. Tüm engeller dünya sınırları içinde
    """
    n_obs = len(scenario.obstacles)
    assert n_obs >= 10, (
        f"[{scenario.name}] En az 10 engel gerekli, {n_obs} var"
    )

    start_xy = scenario.start[:2]
    for i, obs in enumerate(scenario.obstacles):
        assert not point_in_obstacle(start_xy, obs), (
            f"[{scenario.name}] Başlangıç {start_xy} engel #{i} içinde"
        )

    goal_xy = scenario.goal
    for i, obs in enumerate(scenario.obstacles):
        assert not point_in_obstacle(goal_xy, obs), (
            f"[{scenario.name}] Hedef {goal_xy} engel #{i} içinde"
        )

    wx, wy = scenario.world_size
    for i, obs in enumerate(scenario.obstacles):
        if isinstance(obs, CircleObstacle):
            assert (obs.cx - obs.r >= 0 and obs.cx + obs.r <= wx and
                    obs.cy - obs.r >= 0 and obs.cy + obs.r <= wy), (
                f"[{scenario.name}] CircleObstacle #{i} dünya sınırı dışında"
            )
        elif isinstance(obs, RectangleObstacle):
            assert (obs.cx - obs.w / 2 >= 0 and obs.cx + obs.w / 2 <= wx and
                    obs.cy - obs.h / 2 >= 0 and obs.cy + obs.h / 2 <= wy), (
                f"[{scenario.name}] RectangleObstacle #{i} dünya sınırı dışında"
            )
