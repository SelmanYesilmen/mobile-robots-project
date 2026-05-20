"""G7, G8, G9 rapor görsellerini üretir.

Kullanım:
  python scripts/generate_report_figures.py
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s1, make_scenario_s2, make_scenario_s3
from src.visualization.plots import (
    plot_navigator_comparison,
    plot_monte_carlo_summary,
    plot_covariance_ellipses,
)

OUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'data')
os.makedirs(OUT_DIR,  exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def _save(fig, path):
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Kaydedildi: {os.path.basename(path)}")


def main():
    print(f"\n{'='*55}")
    print("  Rapor Görselleri: G7, G8, G9")
    print(f"{'='*55}\n")

    scenarios = [
        ('S1', make_scenario_s1()),
        ('S2', make_scenario_s2()),
        ('S3', make_scenario_s3()),
    ]

    # ------------------------------------------------------------------ G7
    print("--- G7: Navigator Karşılaştırması (APF vs VFH) ---")
    for sc_name, scenario in scenarios:
        print(f"  {sc_name} koşturuluyor...")
        r_apf = run_simulation(scenario, navigator='APF', seed=42, enable_mapping=False)
        r_vfh = run_simulation(scenario, navigator='VFH', seed=42, enable_mapping=False)

        fig = plot_navigator_comparison(
            scenario, r_apf, r_vfh,
            save_path=os.path.join(OUT_DIR, f'G7_comparison_{sc_name}.png'),
        )
        _save(fig, os.path.join(OUT_DIR, f'G7_comparison_{sc_name}.png'))

    # ------------------------------------------------------------------ G8
    print("\n--- G8: Monte Carlo Özet ---")
    json_path = os.path.join(DATA_DIR, 'monte_carlo_results.json')
    if not os.path.exists(json_path):
        print(f"  UYARI: {json_path} bulunamadı — G8 atlandı.")
        print("  Önce 'python scripts/run_monte_carlo.py' çalıştırın.")
    else:
        fig = plot_monte_carlo_summary(
            json_path,
            save_path=os.path.join(OUT_DIR, 'G8_monte_carlo_summary.png'),
        )
        _save(fig, os.path.join(OUT_DIR, 'G8_monte_carlo_summary.png'))

    # ------------------------------------------------------------------ G9
    print("\n--- G9: EKF Kovaryans Elipsleri (S1, VFH) ---")
    scenario_s1 = make_scenario_s1()
    r_s1 = run_simulation(scenario_s1, navigator='VFH', seed=42, enable_mapping=False)
    fig = plot_covariance_ellipses(
        scenario_s1, r_s1, step=50,
        save_path=os.path.join(OUT_DIR, 'G9_covariance_ellipses.png'),
    )
    _save(fig, os.path.join(OUT_DIR, 'G9_covariance_ellipses.png'))

    print(f"\n{'='*55}")
    print("  Tamamlandi. Dosyalar: results/figures/")
    print(f"{'='*55}\n")


if __name__ == '__main__':
    main()
