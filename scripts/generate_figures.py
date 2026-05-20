"""Demo scripti: S1 senaryosunu APF ve VFH ile kostur, karsilastirmali grafikler kaydet."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np

from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s1
from src.visualization.plots import (
    plot_environment,
    plot_path_comparison,
    plot_localization_time_series,
    plot_error_time_series,
    plot_occupancy_grid_evolution,
    plot_lidar_raw_filtered,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)


def _save(fig, path):
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Kaydedildi: {path}")


def _run_and_report(nav_name: str, scenario, enable_mapping: bool = False):
    """Bir navigatörü çalıştır, metrikleri hesapla ve döndür."""
    print(f"\n{'='*55}")
    print(f"  {nav_name} calistiriliyor (S1, seed=42, mapping={enable_mapping})...")
    result = run_simulation(scenario, navigator=nav_name, seed=42,
                            enable_mapping=enable_mapping)

    T     = result['true_states']
    D     = result['dr_states']
    E     = result['ekf_states']
    times = result['times']

    print(f"  {len(times)} adim, son konum: x={T[-1,0]:.2f} m, y={T[-1,1]:.2f} m")

    e_dr  = np.hypot(D[:, 0] - T[:, 0], D[:, 1] - T[:, 1])
    e_ekf = np.hypot(E[:, 0] - T[:, 0], E[:, 1] - T[:, 1])
    rmse_dr  = float(np.sqrt(np.mean(e_dr  ** 2)))
    rmse_ekf = float(np.sqrt(np.mean(e_ekf ** 2)))
    imp      = (rmse_dr - rmse_ekf) / rmse_dr * 100 if rmse_dr > 0 else 0.0

    print(f"  success        = {result['success']}  "
          f"(convergence={result['convergence_reason']})")
    print(f"  t_to_goal      = {result['time_to_goal']:.2f} s")
    print(f"  goal_dist_true = {result['goal_distance_true']:.4f} m")
    print(f"  goal_dist_ekf  = {result['goal_distance_ekf']:.4f} m")
    print(f"  RMSE_DR        = {rmse_dr:.5f} m")
    print(f"  RMSE_EKF       = {rmse_ekf:.5f} m  (iyilesme={imp:+.1f}%)")

    result['_rmse_dr']  = rmse_dr
    result['_rmse_ekf'] = rmse_ekf
    result['_e_dr']     = e_dr
    result['_e_ekf']    = e_ekf
    return result


def _generate_g3(scenario, out_dir):
    """G3: S1 başlangıç pozisyonundan tek LiDAR taraması — ham vs filtrelenmiş."""
    from src.sensors.lidar import Lidar
    from src.core.robot import RobotState

    rng  = np.random.default_rng(42)
    lidar = Lidar(rng=rng)
    sx, sy, sth = scenario.start
    pose = RobotState(x=sx, y=sy, theta=sth)
    scan_raw      = lidar.scan(pose, scenario.obstacles)
    scan_filtered = Lidar.filter(scan_raw)
    fig = plot_lidar_raw_filtered(
        scan_raw, scan_filtered,
        save_path=os.path.join(out_dir, 'G3_lidar_raw_vs_filtered.png'),
    )
    plt.close(fig)
    print(f"  Kaydedildi: {os.path.join(out_dir, 'G3_lidar_raw_vs_filtered.png')}")


def main():
    scenario = make_scenario_s1()

    # ---- APF (mapping açık, G1/G4/G6 için) ----
    r_apf = _run_and_report('APF', scenario, enable_mapping=True)
    T_a, D_a, E_a = r_apf['true_states'], r_apf['dr_states'], r_apf['ekf_states']
    times_a, snaps = r_apf['times'], r_apf['grid_snapshots']

    # ---- VFH (mapping kapalı, sadece navigasyon karşılaştırması) ----
    r_vfh = _run_and_report('VFH', scenario, enable_mapping=False)
    T_v, D_v, E_v = r_vfh['true_states'], r_vfh['dr_states'], r_vfh['ekf_states']
    times_v = r_vfh['times']

    print(f"\n{'='*55}")
    print("  Grafikler kaydediliyor...")

    # ---- G1: Ortam (navigatordan bağımsız) ----
    _save(plot_environment(scenario,
                           save_path=os.path.join(OUT_DIR, 'G1_environment.png')),
          os.path.join(OUT_DIR, 'G1_environment.png'))

    # ---- G3: Ham vs filtrelenmiş LiDAR ----
    _generate_g3(scenario, OUT_DIR)

    # ---- G2_APF / G2_VFH: Yol karşılaştırması ----
    _save(plot_path_comparison(scenario, T_a, D_a, E_a,
                               save_path=os.path.join(OUT_DIR, 'G2_path_comparison_APF.png')),
          os.path.join(OUT_DIR, 'G2_path_comparison_APF.png'))

    _save(plot_path_comparison(scenario, T_v, D_v, E_v,
                               save_path=os.path.join(OUT_DIR, 'G2_path_comparison_VFH.png')),
          os.path.join(OUT_DIR, 'G2_path_comparison_VFH.png'))

    # ---- G4: Lokalizasyon zaman serisi (APF bazlı) ----
    _save(plot_localization_time_series(times_a, T_a, D_a, E_a,
                                        save_path=os.path.join(OUT_DIR, 'G4_localization_time_series.png')),
          os.path.join(OUT_DIR, 'G4_localization_time_series.png'))

    # ---- G5_APF / G5_VFH: Hata zaman serisi ----
    _save(plot_error_time_series(times_a, r_apf['_e_dr'], r_apf['_e_ekf'],
                                  r_apf['_rmse_dr'], r_apf['_rmse_ekf'],
                                  save_path=os.path.join(OUT_DIR, 'G5_error_time_series_APF.png')),
          os.path.join(OUT_DIR, 'G5_error_time_series_APF.png'))

    _save(plot_error_time_series(times_v, r_vfh['_e_dr'], r_vfh['_e_ekf'],
                                  r_vfh['_rmse_dr'], r_vfh['_rmse_ekf'],
                                  save_path=os.path.join(OUT_DIR, 'G5_error_time_series_VFH.png')),
          os.path.join(OUT_DIR, 'G5_error_time_series_VFH.png'))

    # ---- G6: Occupancy grid evrimi (APF bazlı) ----
    if snaps:
        from src.core.utils import logodds_to_prob
        prob_last = logodds_to_prob(snaps[-1])
        explored  = float((np.abs(prob_last - 0.5) > 0.1).mean())
        print(f"  Kesif orani (son snapshot): {explored*100:.1f}%")
        _save(plot_occupancy_grid_evolution(snaps, scenario.world_size,
                                             save_path=os.path.join(OUT_DIR, 'G6_occupancy_grid_evolution.png')),
              os.path.join(OUT_DIR, 'G6_occupancy_grid_evolution.png'))
    else:
        print("  G6 atildi (snapshot yok)")

    # ---- Karşılaştırma tablosu ----
    print(f"\n{'='*55}")
    print("  APF vs VFH Karsilastirmasi")
    print(f"  {'Metrik':<22} {'APF':>10} {'VFH':>10}")
    print(f"  {'-'*44}")
    print(f"  {'t_to_goal (s)':<22} {r_apf['time_to_goal']:>10.2f} {r_vfh['time_to_goal']:>10.2f}")
    print(f"  {'goal_dist_true (m)':<22} {r_apf['goal_distance_true']:>10.4f} {r_vfh['goal_distance_true']:>10.4f}")
    print(f"  {'goal_dist_ekf (m)':<22} {r_apf['goal_distance_ekf']:>10.4f} {r_vfh['goal_distance_ekf']:>10.4f}")
    print(f"  {'RMSE_DR (m)':<22} {r_apf['_rmse_dr']:>10.5f} {r_vfh['_rmse_dr']:>10.5f}")
    print(f"  {'RMSE_EKF (m)':<22} {r_apf['_rmse_ekf']:>10.5f} {r_vfh['_rmse_ekf']:>10.5f}")
    imp_a = (r_apf['_rmse_dr'] - r_apf['_rmse_ekf']) / r_apf['_rmse_dr'] * 100
    imp_v = (r_vfh['_rmse_dr'] - r_vfh['_rmse_ekf']) / r_vfh['_rmse_dr'] * 100
    print(f"  {'EKF iyilesme (%)':<22} {imp_a:>+10.1f} {imp_v:>+10.1f}")
    print(f"  {'success':<22} {str(r_apf['success']):>10} {str(r_vfh['success']):>10}")
    print(f"  {'convergence':<22} {str(r_apf['convergence_reason']):>10} {str(r_vfh['convergence_reason']):>10}")
    print(f"\n  PNG'ler results/figures/ klasorune kaydedildi.")


if __name__ == '__main__':
    main()
