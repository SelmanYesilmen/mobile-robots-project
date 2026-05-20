"""Tests for src/visualization/ — GUI acilmadan Agg backend ile."""
import matplotlib
matplotlib.use('Agg')   # GUI gerekmeden test; import'dan once olmali

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.visualization.plots import (
    plot_environment,
    plot_path_comparison,
    plot_localization_time_series,
    plot_error_time_series,
)
from src.scenarios.definitions import (
    make_scenario_s1,
    CircleObstacle,
    RectangleObstacle,
    Scenario,
)


# ---------------------------------------------------------------------------
# Yardımcı: dummy zaman serisi verileri
# ---------------------------------------------------------------------------

def _dummy_states(n=50):
    t = np.linspace(0, 5, n)
    true = np.column_stack([t * 0.1, t * 0.1, np.zeros(n)])
    dr   = true + np.random.default_rng(0).normal(0, 0.02, true.shape)
    ekf  = true + np.random.default_rng(1).normal(0, 0.01, true.shape)
    return t, true, dr, ekf


# ---------------------------------------------------------------------------
# Test 1 — plot_environment: figure objesi dondurmeli
# ---------------------------------------------------------------------------

def test_plot_environment_returns_figure():
    scenario = make_scenario_s1()
    fig = plot_environment(scenario)
    assert fig is not None
    assert hasattr(fig, 'savefig'), "Figure objesi degil"
    plt.close(fig)


def test_plot_environment_mixed_obstacles():
    """Hem daire hem dikdortgen engelli senaryoda hata vermemeli."""
    scenario = Scenario(
        name='test',
        world_size=(10.0, 10.0),
        start=(1.0, 1.0, 0.0),
        goal=(9.0, 9.0),
        obstacles=[
            CircleObstacle(cx=3.0, cy=3.0, r=0.5),
            RectangleObstacle(cx=7.0, cy=7.0, w=1.0, h=1.0),
        ],
    )
    fig = plot_environment(scenario)
    assert fig is not None
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 2 — plot_path_comparison
# ---------------------------------------------------------------------------

def test_plot_path_comparison_returns_figure():
    t, true, dr, ekf = _dummy_states()
    scenario = make_scenario_s1()
    fig = plot_path_comparison(scenario, true, dr, ekf)
    assert fig is not None
    plt.close(fig)


def test_plot_path_comparison_single_point():
    """Tek noktalik path'te hata vermemeli."""
    scenario = make_scenario_s1()
    p = np.array([[2.0, 2.0, 0.785]])
    fig = plot_path_comparison(scenario, p, p, p)
    assert fig is not None
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 3 — plot_localization_time_series
# ---------------------------------------------------------------------------

def test_plot_localization_time_series_returns_figure():
    t, true, dr, ekf = _dummy_states()
    fig = plot_localization_time_series(t, true, dr, ekf)
    assert fig is not None
    plt.close(fig)


def test_plot_localization_axes_count():
    """3 alt-grafik (x, y, theta) olmali."""
    t, true, dr, ekf = _dummy_states()
    fig = plot_localization_time_series(t, true, dr, ekf)
    assert len(fig.axes) == 3, f"Beklenen 3 eksen, bulunan: {len(fig.axes)}"
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 4 — plot_error_time_series
# ---------------------------------------------------------------------------

def test_plot_error_time_series_returns_figure():
    t, true, dr, ekf = _dummy_states()
    e_dr  = np.hypot(dr[:, 0] - true[:, 0], dr[:, 1] - true[:, 1])
    e_ekf = np.hypot(ekf[:, 0] - true[:, 0], ekf[:, 1] - true[:, 1])
    rmse_dr  = float(np.sqrt(np.mean(e_dr  ** 2)))
    rmse_ekf = float(np.sqrt(np.mean(e_ekf ** 2)))
    fig = plot_error_time_series(t, e_dr, e_ekf, rmse_dr, rmse_ekf)
    assert fig is not None
    plt.close(fig)


def test_plot_error_time_series_legend_contains_rmse():
    """Legend metninde RMSE degeri olmali."""
    t, true, dr, ekf = _dummy_states()
    e_dr  = np.abs(dr[:, 0] - true[:, 0])
    e_ekf = np.abs(ekf[:, 0] - true[:, 0])
    rmse_dr, rmse_ekf = 0.123, 0.045
    fig = plot_error_time_series(t, e_dr, e_ekf, rmse_dr, rmse_ekf)
    ax = fig.axes[0]
    legend_text = ' '.join(t.get_text() for t in ax.get_legend().get_texts())
    assert '0.123' in legend_text, f"rmse_dr legend'de yok: {legend_text}"
    assert '0.045' in legend_text, f"rmse_ekf legend'de yok: {legend_text}"
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 5 — save_path: PNG dosyası yazılmalı
# ---------------------------------------------------------------------------

def test_plot_environment_saves_file(tmp_path):
    path = str(tmp_path / 'env.png')
    fig = plot_environment(make_scenario_s1(), save_path=path)
    plt.close(fig)
    import os
    assert os.path.exists(path), f"Dosya olusturulmadi: {path}"
    assert os.path.getsize(path) > 1000, "PNG cok kucuk, bos olabilir"
