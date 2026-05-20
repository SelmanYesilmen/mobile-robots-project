"""Gürültü dayanıklılık çalışması — Spec §6.4.3.

S1 + VFH, 4 gürültü seviyesi × 5 tohum = 20 koşturma.
Sensor gürültü parametreleri runtime'da ölçeklenir (monkey-patch).

Kullanım:
  python scripts/noise_robustness_study.py
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Temel gürültü değerleri (config'den)
from src.config import (
    LIDAR_SIGMA_D, LIDAR_P_OUTLIER,
    IMU_SIGMA_THETA,
    ENCODER_SIGMA_V, ENCODER_SIGMA_OMEGA,
    FIGURE_DPI,
)
import src.sensors.lidar    as _lidar_mod
import src.sensors.imu      as _imu_mod
import src.sensors.encoder  as _enc_mod

from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s1
from src.analysis.metrics import extract_metrics_from_result

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# Deney parametreleri
MULTIPLIERS = [0.5, 1.0, 2.0, 5.0]
STUDY_SEEDS = [42, 123, 456, 789, 1024]


def _set_noise(mult: float):
    """Tüm sensör gürültü parametrelerini çarpanla ölçekle."""
    _lidar_mod.LIDAR_SIGMA_D    = LIDAR_SIGMA_D    * mult
    _lidar_mod.LIDAR_P_OUTLIER  = min(LIDAR_P_OUTLIER  * mult, 0.5)
    _imu_mod.IMU_SIGMA_THETA    = IMU_SIGMA_THETA   * mult
    _enc_mod.ENCODER_SIGMA_V    = ENCODER_SIGMA_V   * mult
    _enc_mod.ENCODER_SIGMA_OMEGA = ENCODER_SIGMA_OMEGA * mult


def _restore_noise():
    """Orijinal gürültü değerlerine döndür."""
    _set_noise(1.0)


def main():
    scenario = make_scenario_s1()

    print(f"\n{'='*55}")
    print("  Gürültü Dayanıklılık Çalışması")
    print(f"  S1 + VFH, {len(MULTIPLIERS)} seviye × {len(STUDY_SEEDS)} tohum "
          f"= {len(MULTIPLIERS)*len(STUDY_SEEDS)} koşturma")
    print(f"{'='*55}\n")

    # Sonuçlar: {mult: {'rmse_dr': [...], 'rmse_ekf': [...], 'success': [...]}}
    agg = {m: {'rmse_dr': [], 'rmse_ekf': [], 'success': []} for m in MULTIPLIERS}

    total   = len(MULTIPLIERS) * len(STUDY_SEEDS)
    counter = 0

    for mult in MULTIPLIERS:
        _set_noise(mult)
        for seed in STUDY_SEEDS:
            counter += 1
            print(f"  [{counter:2d}/{total}] gürültü={mult:.1f}x  seed={seed} ...",
                  end='', flush=True)
            try:
                result = run_simulation(scenario, navigator='VFH', seed=seed,
                                        enable_mapping=False)
                m = extract_metrics_from_result(result, scenario)
                agg[mult]['rmse_dr'].append(m.rmse_pos_dr)
                agg[mult]['rmse_ekf'].append(m.rmse_pos_ekf)
                agg[mult]['success'].append(m.success)
                s = 'OK' if m.success else 'FAIL'
                print(f" {s}  DR={m.rmse_pos_dr:.3f}  EKF={m.rmse_pos_ekf:.3f}")
            except Exception as exc:
                print(f" HATA: {exc}")

    _restore_noise()

    # ---------------------------------------------------------------- G10
    mult_labels  = [f'{m}×' for m in MULTIPLIERS]
    dr_means  = [np.mean(agg[m]['rmse_dr'])  for m in MULTIPLIERS]
    ekf_means = [np.mean(agg[m]['rmse_ekf']) for m in MULTIPLIERS]
    dr_stds   = [np.std(agg[m]['rmse_dr'])   for m in MULTIPLIERS]
    ekf_stds  = [np.std(agg[m]['rmse_ekf'])  for m in MULTIPLIERS]
    suc_rates = [np.mean(agg[m]['success']) * 100 for m in MULTIPLIERS]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=FIGURE_DPI)

    # Sol: RMSE vs gürültü çarpanı
    ax = axes[0]
    ax.errorbar(MULTIPLIERS, dr_means,  yerr=dr_stds,  fmt='o-',
                color='#888888', linewidth=2, capsize=5, label='Dead Reckoning')
    ax.errorbar(MULTIPLIERS, ekf_means, yerr=ekf_stds, fmt='s-',
                color='#1f77b4', linewidth=2, capsize=5, label='EKF')
    ax.set_xlabel('Gürültü Çarpanı', fontsize=12)
    ax.set_ylabel('RMSE_pos [m]', fontsize=12)
    ax.set_title('Gürültü Dayanıklılığı — RMSE', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.set_xticks(MULTIPLIERS)
    ax.set_xticklabels(mult_labels)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    # Sağ: Başarı oranı vs gürültü
    ax2 = axes[1]
    ax2.bar(mult_labels, suc_rates, color='#2ca02c', alpha=0.8, edgecolor='black')
    for xi, val in enumerate(suc_rates):
        ax2.text(xi, val + 1.5, f'{val:.0f}%', ha='center', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Gürültü Çarpanı', fontsize=12)
    ax2.set_ylabel('Başarı Oranı [%]', fontsize=12)
    ax2.set_title('Gürültü Dayanıklılığı — Başarı', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 115)
    ax2.grid(axis='y', alpha=0.3)

    fig.suptitle('VFH Gürültü Dayanıklılık Çalışması (S1, 5 tohum)',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, 'G10_noise_robustness.png')
    fig.savefig(out_path, bbox_inches='tight', dpi=FIGURE_DPI)
    plt.close(fig)
    print(f"\n  Kaydedildi: {out_path}")

    # Özet tablo
    print(f"\n{'='*52}")
    print(f"  {'Gürültü':<10} {'RMSE_DR':>10} {'RMSE_EKF':>10} {'EKF iyil.':>10} {'Başarı':>8}")
    print(f"  {'-'*50}")
    for mult, dr, ekf, suc in zip(MULTIPLIERS, dr_means, ekf_means, suc_rates):
        imp = (dr - ekf) / dr * 100 if dr > 0 else 0
        print(f"  {mult:.1f}x       {dr:>10.4f} {ekf:>10.4f} {imp:>+9.1f}% {suc:>7.0f}%")
    print(f"{'='*52}\n")


if __name__ == '__main__':
    main()
