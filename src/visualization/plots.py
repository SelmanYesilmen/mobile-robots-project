"""Post-run grafikleri. Spec §12.2 — G1–G9."""
import matplotlib
matplotlib.use('Agg')  # GUI gerektirmeyen backend (test + script uyumlu)

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    COLOR_DR, COLOR_EKF, COLOR_GOAL, COLOR_OBSTACLE,
    COLOR_START, COLOR_TRUE, FIGURE_DPI,
)
from src.core.utils import logodds_to_prob
from src.visualization.styles import configure_axis_equal, setup_plot

COLOR_APF = '#d62728'   # Kırmızı — APF yolu
COLOR_VFH = '#1f77b4'   # Mavi — VFH yolu


# ---------------------------------------------------------------------------
# Yardımcı
# ---------------------------------------------------------------------------

def _draw_obstacles(ax, obstacles):
    """Engelleri ax üzerine çiz."""
    for obs in obstacles:
        name = obs.__class__.__name__
        if name == 'CircleObstacle':
            ax.add_patch(patches.Circle(
                (obs.cx, obs.cy), obs.r,
                facecolor=COLOR_OBSTACLE, edgecolor='black', alpha=0.6,
            ))
        elif name == 'RectangleObstacle':
            ax.add_patch(patches.Rectangle(
                (obs.cx - obs.w / 2, obs.cy - obs.h / 2), obs.w, obs.h,
                facecolor=COLOR_OBSTACLE, edgecolor='black', alpha=0.6,
            ))


# ---------------------------------------------------------------------------
# G1: Ortam haritası
# ---------------------------------------------------------------------------

def plot_environment(scenario, save_path=None):
    """G1: Ust-ten gorunus, engeller, baslangic, hedef. Spec §12.2."""
    fig, ax = plt.subplots(figsize=(8, 8), dpi=FIGURE_DPI)

    _draw_obstacles(ax, scenario.obstacles)

    # Başlangıç: yeşil daire + yön oku
    sx, sy, sth = scenario.start
    ax.plot(sx, sy, 'o', color=COLOR_START, markersize=14, label='Baslangic', zorder=5)
    ax.annotate(
        '', xy=(sx + 0.7 * np.cos(sth), sy + 0.7 * np.sin(sth)),
        xytext=(sx, sy),
        arrowprops=dict(arrowstyle='->', color=COLOR_START, lw=2),
    )

    # Hedef: kırmızı yıldız
    gx, gy = scenario.goal
    ax.plot(gx, gy, '*', color=COLOR_GOAL, markersize=18, label='Hedef', zorder=5)

    # Engel legend proxy (Rectangle, Patch abstract oldugu icin kullanilmaz)
    ax.add_patch(patches.Rectangle(
        (0, 0), 0, 0,
        facecolor=COLOR_OBSTACLE, edgecolor='black', alpha=0.6, label='Engel',
    ))

    setup_plot(ax, f"Senaryo {scenario.name} — Ortam Haritasi",
               'x [m]', 'y [m]')
    configure_axis_equal(ax, scenario.world_size)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# G2: Yol karşılaştırması
# ---------------------------------------------------------------------------

def plot_path_comparison(scenario, true_path, dr_path, ekf_path, save_path=None):
    """G2: Ground truth, DR, EKF yollari ayni eksende. Spec §12.2."""
    fig, ax = plt.subplots(figsize=(8, 8), dpi=FIGURE_DPI)

    _draw_obstacles(ax, scenario.obstacles)

    ax.plot(true_path[:, 0], true_path[:, 1], '-',
            color=COLOR_TRUE, linewidth=2.0, label='Gercek Yol (Ground Truth)')
    ax.plot(dr_path[:, 0],   dr_path[:, 1],   '--',
            color=COLOR_DR,   linewidth=1.5, label='Dead Reckoning Tahmini')
    ax.plot(ekf_path[:, 0],  ekf_path[:, 1],  '-',
            color=COLOR_EKF,  linewidth=1.5, label='EKF Tahmini')

    # Başlangıç / hedef işaretçileri
    ax.plot(*scenario.start[:2], 'o', color=COLOR_START, markersize=12, zorder=5)
    ax.plot(*scenario.goal,      '*', color=COLOR_GOAL,  markersize=18, zorder=5)

    setup_plot(ax, f"Yol Karsilastirmasi — {scenario.name}",
               'x [m]', 'y [m]')
    configure_axis_equal(ax, scenario.world_size)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# G4: Lokalizasyon zaman serisi
# ---------------------------------------------------------------------------

def plot_localization_time_series(
    times, true_states, dr_states, ekf_states, save_path=None
):
    """G4: x(t), y(t), theta(t) karsilastirmasi. Spec §12.2."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, dpi=FIGURE_DPI)

    state_labels = ['x [m]', 'y [m]', 'theta [rad]']
    titles       = ['Pozisyon x', 'Pozisyon y', 'Yonelim theta']

    for i in range(3):
        axes[i].plot(times, true_states[:, i], '-',
                     color=COLOR_TRUE, linewidth=1.5, label='Gercek')
        axes[i].plot(times, dr_states[:, i],   '--',
                     color=COLOR_DR,   linewidth=1.2, label='Dead Reckoning')
        axes[i].plot(times, ekf_states[:, i],  '-',
                     color=COLOR_EKF,  linewidth=1.2, label='EKF')
        setup_plot(axes[i], titles[i],
                   'Zaman [s]' if i == 2 else '', state_labels[i])

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# G5: Hata zaman serisi
# ---------------------------------------------------------------------------

def plot_occupancy_grid_evolution(grid_snapshots, world_size=(20.0, 20.0),
                                   save_path=None):
    """G6: Occupancy grid evrimi — 3 snapshot (t=0%, 50%, 100%). Spec §12.2."""
    n = len(grid_snapshots)
    titles = ['t = 0% (Baslangic)', 't = 50% (Orta)', 't = 100% (Son)'][:n]

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), dpi=FIGURE_DPI)
    if n == 1:
        axes = [axes]

    for ax, snap, title in zip(axes, grid_snapshots, titles):
        prob = logodds_to_prob(snap)
        ax.imshow(prob, cmap='gray_r', origin='lower', vmin=0, vmax=1,
                  extent=[0, world_size[0], 0, world_size[1]])
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('x [m]', fontsize=9)
        ax.set_ylabel('y [m]', fontsize=9)
        ax.tick_params(labelsize=8)

    fig.suptitle('Occupancy Grid Evrimi', fontsize=13, fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


def plot_lidar_raw_filtered(scan_raw, scan_filtered, save_path=None):
    """G3: Ham ve filtrelenmiş LiDAR taraması — 2 polar subplot. Spec §6.3."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=FIGURE_DPI,
                             subplot_kw=dict(projection='polar'))

    for ax, scan, title, color in (
        (axes[0], scan_raw,      'Ham LiDAR (Raw)',        'red'),
        (axes[1], scan_filtered, 'Filtrelenmiş LiDAR',     'steelblue'),
    ):
        theta = scan.angles
        r     = scan.ranges
        ax.scatter(theta, r, s=4, c=color, alpha=0.7, linewidths=0)
        ax.set_title(title, pad=14, fontsize=11, fontweight='bold')
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(1)
        ax.tick_params(labelsize=7)
        ax.set_rlabel_position(45)

    fig.suptitle('LiDAR Taramasi: Ham vs Filtrelenmiş', fontsize=13, fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# G7: Navigator karşılaştırması (APF vs VFH, aynı senaryo)
# ---------------------------------------------------------------------------

def plot_navigator_comparison(scenario, apf_result, vfh_result, save_path=None):
    """G7: APF ve VFH yolları yan yana, aynı engel haritasında. Spec §12.2."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=FIGURE_DPI)

    titles  = [f'APF — {scenario.name}', f'VFH — {scenario.name}']
    results = [apf_result, vfh_result]
    colors  = [COLOR_APF, COLOR_VFH]

    for ax, result, title, color in zip(axes, results, titles, colors):
        _draw_obstacles(ax, scenario.obstacles)

        T = result['true_states']
        ax.plot(T[:, 0], T[:, 1], '-', color=color, linewidth=2.0,
                label='Robot yolu (Ground Truth)', zorder=3)

        # Başlangıç ve hedef
        ax.plot(*scenario.start[:2], 'o', color=COLOR_START, markersize=12,
                zorder=5, label='Başlangıç')
        ax.plot(*scenario.goal, '*', color=COLOR_GOAL,  markersize=18,
                zorder=5, label='Hedef')

        # Başarısız koşturmada son konum X ile işaretle
        if not result['success']:
            ax.plot(T[-1, 0], T[-1, 1], 'x', color='black',
                    markersize=16, markeredgewidth=3, zorder=6,
                    label=f'Takılma noktası\n({T[-1,0]:.1f},{T[-1,1]:.1f})')

        status = 'BASARILI' if result['success'] else f'BASARISIZ (d={result["goal_distance_true"]:.2f}m)'
        ax.set_title(f'{title}\n{status}', fontsize=11, fontweight='bold')
        setup_plot(ax, '', 'x [m]', 'y [m]')
        configure_axis_equal(ax, scenario.world_size)
        ax.legend(fontsize=8, loc='upper left')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# G8: Monte Carlo özet istatistik grafiği
# ---------------------------------------------------------------------------

def plot_monte_carlo_summary(json_path, save_path=None):
    """G8: Başarı oranı ve RMSE_EKF — gruplu bar chart. Spec §12.2."""
    import json
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    scenarios  = ['S1', 'S2', 'S3']
    navigators = ['APF', 'VFH']
    nav_colors = [COLOR_APF, COLOR_VFH]

    x        = np.arange(len(scenarios))
    width    = 0.35

    # Veri topla
    success_rate = {nav: [] for nav in navigators}
    rmse_ekf_m   = {nav: [] for nav in navigators}
    rmse_ekf_e   = {nav: [] for nav in navigators}

    for sc in scenarios:
        for nav in navigators:
            agg = data['results'][sc][nav]['aggregate']
            success_rate[nav].append(agg['success_rate'] * 100)
            rmse_ekf_m[nav].append(agg['rmse_pos_ekf']['mean'] * 100)   # cm
            rmse_ekf_e[nav].append(agg['rmse_pos_ekf']['std']  * 100)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=FIGURE_DPI)

    # --- Subplot 1: Başarı oranı ---
    ax = axes[0]
    for i, (nav, col) in enumerate(zip(navigators, nav_colors)):
        bars = ax.bar(x + i * width - width / 2, success_rate[nav],
                      width, label=nav, color=col, alpha=0.85, edgecolor='black')
        for bar, val in zip(bars, success_rate[nav]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f'{val:.0f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_ylabel('Başarı Oranı [%]', fontsize=11)
    ax.set_title('Monte Carlo Başarı Oranı\n(10 tohum × 3 senaryo)', fontsize=11, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    # --- Subplot 2: RMSE_EKF ---
    ax = axes[1]
    for i, (nav, col) in enumerate(zip(navigators, nav_colors)):
        ax.bar(x + i * width - width / 2, rmse_ekf_m[nav],
               width, yerr=rmse_ekf_e[nav], label=nav,
               color=col, alpha=0.85, edgecolor='black',
               capsize=5, error_kw=dict(elinewidth=1.5))

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=12)
    ax.set_ylabel('RMSE_EKF [cm]', fontsize=11)
    ax.set_title('EKF Konum RMSE (ort ± std)\n(10 tohum × 3 senaryo)', fontsize=11, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    fig.suptitle('APF vs VFH — Monte Carlo Karşılaştırması', fontsize=14, fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# G9: EKF kovaryans elipsleri
# ---------------------------------------------------------------------------

def _cov_ellipse(ax, cx, cy, cov2x2, n_sigma=2, **kwargs):
    """2×2 kovaryans matrisinden elips çiz."""
    vals, vecs = np.linalg.eigh(cov2x2)
    vals = np.maximum(vals, 0.0)   # sayısal hata önlemi
    angle = float(np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1])))
    w = 2 * n_sigma * float(np.sqrt(vals[-1]))
    h = 2 * n_sigma * float(np.sqrt(vals[0]))
    ellipse = patches.Ellipse((cx, cy), width=w, height=h,
                               angle=angle, **kwargs)
    ax.add_patch(ellipse)


def plot_covariance_ellipses(scenario, result, step=50, save_path=None):
    """G9: Robot yolu boyunca 2σ EKF kovaryans elipsleri. Spec §12.2."""
    T    = result['true_states']
    E    = result['ekf_states']
    covs = result['ekf_covariances']   # (N, 3, 3)

    fig, ax = plt.subplots(figsize=(9, 9), dpi=FIGURE_DPI)
    _draw_obstacles(ax, scenario.obstacles)

    # Ground truth yolu
    ax.plot(T[:, 0], T[:, 1], '-', color=COLOR_TRUE, linewidth=1.5,
            label='Gercek yol', zorder=3)
    # EKF yolu
    ax.plot(E[:, 0], E[:, 1], '--', color=COLOR_EKF, linewidth=1.2,
            label='EKF tahmini', zorder=3)

    # Her step adımda kovaryans elipsi
    for i in range(0, len(E), step):
        cov2 = covs[i, :2, :2]
        _cov_ellipse(ax, E[i, 0], E[i, 1], cov2, n_sigma=2,
                     fill=False, edgecolor=COLOR_EKF, linewidth=0.8,
                     alpha=0.6, zorder=4)

    ax.plot(*scenario.start[:2], 'o', color=COLOR_START, markersize=12, zorder=5)
    ax.plot(*scenario.goal,      '*', color=COLOR_GOAL,  markersize=18, zorder=5)

    # Sahte legend için elips proxy
    from matplotlib.lines import Line2D
    legend_els = [
        Line2D([0], [0], color=COLOR_TRUE, linewidth=2,  label='Gercek yol'),
        Line2D([0], [0], color=COLOR_EKF,  linewidth=1.5, linestyle='--', label='EKF tahmini'),
        patches.Patch(facecolor='none', edgecolor=COLOR_EKF, label='2σ kovaryans elipsi'),
    ]
    ax.legend(handles=legend_els, fontsize=9)

    setup_plot(ax, f'EKF Kovaryans Elipsleri — {scenario.name}', 'x [m]', 'y [m]')
    configure_axis_equal(ax, scenario.world_size)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig


def plot_error_time_series(
    times, e_pos_dr, e_pos_ekf, rmse_dr, rmse_ekf, save_path=None
):
    """G5: Pozisyon hatasi + RMSE karsilastirmasi. Spec §12.2."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=FIGURE_DPI)

    ax.plot(times, e_pos_dr,  color=COLOR_DR,  linewidth=1.5,
            label=f'Dead Reckoning (RMSE = {rmse_dr:.3f} m)')
    ax.plot(times, e_pos_ekf, color=COLOR_EKF, linewidth=1.5,
            label=f'EKF          (RMSE = {rmse_ekf:.3f} m)')

    # RMSE yatay çizgiler
    ax.axhline(rmse_dr,  color=COLOR_DR,  linestyle=':', linewidth=1.0, alpha=0.7)
    ax.axhline(rmse_ekf, color=COLOR_EKF, linestyle=':', linewidth=1.0, alpha=0.7)

    ax.set_ylim(bottom=0)
    setup_plot(ax, 'Pozisyon Hatasi Zaman Serisi', 'Zaman [s]', 'Hata [m]')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=FIGURE_DPI)
    return fig
