"""Tests for src/scenarios/definitions.py — temel yapı ve instantiation."""
import pytest

from src.scenarios.definitions import (
    Obstacle,
    CircleObstacle,
    RectangleObstacle,
    Scenario,
    make_scenario_s1,
    make_scenario_s2,
    make_scenario_s3,
    ALL_SCENARIOS,
)
from src.scenarios.validation import validate_scenario, point_in_obstacle


def test_circle_obstacle_instantiation():
    obs = CircleObstacle(cx=5.0, cy=3.0, r=0.5)
    assert obs.cx == 5.0
    assert obs.cy == 3.0
    assert obs.r == 0.5


def test_rectangle_obstacle_instantiation():
    obs = RectangleObstacle(cx=10.0, cy=8.0, w=2.0, h=1.5)
    assert obs.cx == 10.0
    assert obs.cy == 8.0
    assert obs.w == 2.0
    assert obs.h == 1.5


def test_scenario_instantiation():
    obstacles = [
        CircleObstacle(cx=6.0, cy=5.0, r=0.5),
        RectangleObstacle(cx=4.0, cy=10.0, w=1.5, h=0.8),
    ]
    sc = Scenario(
        name="test_scenario",
        world_size=(20.0, 20.0),
        start=(2.0, 2.0, 0.0),
        goal=(18.0, 18.0),
        obstacles=obstacles,
    )
    assert sc.name == "test_scenario"
    assert sc.world_size == (20.0, 20.0)
    assert sc.start == (2.0, 2.0, 0.0)
    assert sc.goal == (18.0, 18.0)
    assert len(sc.obstacles) == 2
    assert sc.max_time == 60.0
    assert sc.goal_tolerance == 0.3


def test_scenario_custom_time_and_tolerance():
    sc = Scenario(
        name="custom",
        world_size=(10.0, 10.0),
        start=(0.0, 0.0, 0.0),
        goal=(9.0, 9.0),
        obstacles=[],
        max_time=30.0,
        goal_tolerance=0.5,
    )
    assert sc.max_time == 30.0
    assert sc.goal_tolerance == 0.5


def test_circle_is_obstacle_subclass():
    obs = CircleObstacle(cx=1.0, cy=1.0, r=0.3)
    assert isinstance(obs, Obstacle)


def test_rectangle_is_obstacle_subclass():
    obs = RectangleObstacle(cx=2.0, cy=2.0, w=1.0, h=1.0)
    assert isinstance(obs, Obstacle)


def test_ray_intersect_implemented():
    """Adım 4 sonrası ray_intersect artık çalışıyor olmalı."""
    circle = CircleObstacle(cx=5.0, cy=0.0, r=1.0)
    rect = RectangleObstacle(cx=5.0, cy=0.0, w=2.0, h=2.0)
    # Daire: robot (0,0) açı=0, daire merkezi (5,0) r=1 → t=4.0
    t_c = circle.ray_intersect(0.0, 0.0, 0.0)
    assert t_c is not None and abs(t_c - 4.0) < 1e-9
    # Dikdörtgen: aynı geometri → t=4.0
    t_r = rect.ray_intersect(0.0, 0.0, 0.0)
    assert t_r is not None and abs(t_r - 4.0) < 1e-9


# ---------------------------------------------------------------------------
# Validation testleri
# ---------------------------------------------------------------------------

def test_s1_validation():
    """S1 senaryosu geçerli olmalı."""
    validate_scenario(make_scenario_s1())


def test_s2_validation():
    """S2 senaryosu geçerli olmalı."""
    validate_scenario(make_scenario_s2())


def test_s3_validation():
    """S3 senaryosu geçerli olmalı."""
    validate_scenario(make_scenario_s3())


def test_all_scenarios_min_10_obstacles():
    """ALL_SCENARIOS dict'indeki her senaryo >= 10 engel içermeli."""
    for name, factory in ALL_SCENARIOS.items():
        sc = factory()
        assert len(sc.obstacles) >= 10, (
            f"{name}: {len(sc.obstacles)} engel var, en az 10 gerekli"
        )


def test_point_in_obstacle_circle():
    """point_in_obstacle: daire içi/dışı doğru sınıflandırılmalı."""
    obs = CircleObstacle(cx=5.0, cy=5.0, r=1.0)
    assert point_in_obstacle((5.0, 5.0), obs)       # merkez → içinde
    assert point_in_obstacle((5.5, 5.0), obs)       # yarıçap içi
    assert not point_in_obstacle((6.5, 5.0), obs)   # dışarıda
    assert not point_in_obstacle((5.0, 6.5), obs)   # dışarıda


def test_point_in_obstacle_rectangle():
    """point_in_obstacle: dikdörtgen içi/dışı doğru sınıflandırılmalı."""
    obs = RectangleObstacle(cx=10.0, cy=10.0, w=4.0, h=2.0)
    assert point_in_obstacle((10.0, 10.0), obs)     # merkez → içinde
    assert point_in_obstacle((11.5, 10.5), obs)     # iç nokta
    assert not point_in_obstacle((12.5, 10.0), obs) # w/2 dışında
    assert not point_in_obstacle((10.0, 11.5), obs) # h/2 dışında


def test_invalid_scenario_too_few_obstacles():
    """10'dan az engel → AssertionError."""
    sc = Scenario(
        name="invalid",
        world_size=(20.0, 20.0),
        start=(2.0, 2.0, 0.0),
        goal=(18.0, 18.0),
        obstacles=[CircleObstacle(5.0, 5.0, 0.5)],
        max_time=60.0,
    )
    with pytest.raises(AssertionError, match="En az 10 engel"):
        validate_scenario(sc)


def test_invalid_scenario_start_in_obstacle():
    """Başlangıç engel içinde → AssertionError."""
    obstacles = [CircleObstacle(2.0, 2.0, 0.5)] + [
        CircleObstacle(float(i + 5), 5.0, 0.3) for i in range(9)
    ]
    sc = Scenario(
        name="invalid_start",
        world_size=(20.0, 20.0),
        start=(2.0, 2.0, 0.0),   # dairenin merkezi → içinde
        goal=(18.0, 18.0),
        obstacles=obstacles,
        max_time=60.0,
    )
    with pytest.raises(AssertionError, match="Başlangıç"):
        validate_scenario(sc)


def test_invalid_scenario_goal_in_obstacle():
    """Hedef engel içinde → AssertionError."""
    obstacles = [CircleObstacle(18.0, 18.0, 0.5)] + [
        CircleObstacle(float(i + 4), 5.0, 0.3) for i in range(9)
    ]
    sc = Scenario(
        name="invalid_goal",
        world_size=(20.0, 20.0),
        start=(2.0, 2.0, 0.0),
        goal=(18.0, 18.0),       # dairenin merkezi → içinde
        obstacles=obstacles,
        max_time=60.0,
    )
    with pytest.raises(AssertionError, match="Hedef"):
        validate_scenario(sc)
