"""Monte Carlo deneyi: 3 senaryo × 2 navigatör × 10 tohum = 60 koşturma.

Kullanım:
  python scripts/run_monte_carlo.py          # Tam 60 koşturma
  python scripts/run_monte_carlo.py --quick  # 2 tohum, 4 koşturma (test)
"""
import sys
import os
import json
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from dataclasses import asdict

from src.main import run_simulation
from src.config import MC_SEEDS
from src.scenarios.definitions import (
    make_scenario_s1, make_scenario_s2, make_scenario_s3,
)
from src.analysis.metrics import extract_metrics_from_result, aggregate_monte_carlo

# ---------------------------------------------------------------------------
# Yapılandırma
# ---------------------------------------------------------------------------

SCENARIOS = [
    ('S1', make_scenario_s1),
    ('S2', make_scenario_s2),
    ('S3', make_scenario_s3),
]

NAVIGATORS = ['APF', 'VFH']

OUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'results', 'data')
OUT_FILE = os.path.join(OUT_DIR, 'monte_carlo_results.json')


# ---------------------------------------------------------------------------
# Çalıştır
# ---------------------------------------------------------------------------

def run_all(seeds, active_scenarios=None):
    """Tüm kombinasyonları koştur, sonuçları döndür."""
    if active_scenarios is None:
        active_scenarios = SCENARIOS
    os.makedirs(OUT_DIR, exist_ok=True)

    total   = len(active_scenarios) * len(NAVIGATORS) * len(seeds)
    counter = 0
    t0_all  = time.time()

    # results[scenario_name][navigator] = list of RunMetrics
    results: dict = {sn: {nav: [] for nav in NAVIGATORS} for sn, _ in active_scenarios}

    for sc_name, sc_factory in active_scenarios:
        for nav in NAVIGATORS:
            for seed in seeds:
                counter += 1
                scenario = sc_factory()
                t0 = time.time()
                print(f"  [{counter:2d}/{total}] {sc_name}/{nav} seed={seed:<6} ...",
                      end='', flush=True)

                try:
                    result = run_simulation(
                        scenario,
                        navigator=nav,
                        seed=seed,
                        enable_mapping=False,
                    )
                    m = extract_metrics_from_result(result, scenario)
                    status = 'OK ' if m.success else 'FAIL'
                except Exception as exc:
                    print(f" HATA: {exc}")
                    continue

                elapsed = time.time() - t0
                print(f" {status}  d_true={result['goal_distance_true']:.3f}m  "
                      f"t={result['time_to_goal']:.1f}s  ({elapsed:.1f}s)")

                results[sc_name][nav].append(m)

    print(f"\n  Toplam süre: {time.time() - t0_all:.1f}s")
    return results


def print_summary(results, seeds, active_scenarios=None):
    """Özet tablo."""
    if active_scenarios is None:
        active_scenarios = SCENARIOS
    hdr = (f"  {'Senaryo':<8} {'Nav':<5} {'Başarı':>8}  "
           f"{'t_goal (mean±std)':<22}  {'RMSE_EKF (mean±std)':<22}  "
           f"{'Min engel (m)':<15}  {'EKF iyil. %'}")
    print('\n' + '=' * len(hdr))
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))

    for sc_name, _ in active_scenarios:
        for nav in NAVIGATORS:
            runs = results[sc_name][nav]
            if not runs:
                print(f"  {sc_name:<8} {nav:<5}  (koşturma yok)")
                continue
            agg = aggregate_monte_carlo(runs)
            t_m  = agg['time_to_goal']['mean']
            t_s  = agg['time_to_goal']['std']
            ek_m = agg['rmse_pos_ekf']['mean']
            ek_s = agg['rmse_pos_ekf']['std']
            mn_m = agg['min_obstacle_distance']['mean']
            imp  = agg['ekf_improvement_pct']['mean']
            suc  = f"{agg['n_success']}/{agg['n_runs']}"

            print(f"  {sc_name:<8} {nav:<5} {suc:>8}  "
                  f"{t_m:7.1f} ± {t_s:5.1f}  {'':3}"
                  f"{ek_m:.4f} ± {ek_s:.4f}  {'':3}"
                  f"{mn_m:10.3f}  {'':5}"
                  f"{imp:+.1f}%")

    print('=' * len(hdr))


def save_json(results, seeds):
    """Sonuçları JSON'a kaydet."""
    serial = {}
    for sc_name, nav_dict in results.items():
        serial[sc_name] = {}
        for nav, runs in nav_dict.items():
            serial[sc_name][nav] = {
                'runs':      [asdict(r) for r in runs],
                'aggregate': aggregate_monte_carlo(runs),
            }

    meta = {
        'seeds':    seeds,
        'n_runs':   sum(len(runs)
                        for nav_dict in results.values()
                        for runs in nav_dict.values()),
    }
    output = {'meta': meta, 'results': serial}

    with open(OUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  JSON kaydedildi: {OUT_FILE}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Monte Carlo navigasyon deneyi')
    parser.add_argument('--quick', action='store_true',
                        help='Sadece ilk 2 tohum (hızlı test)')
    parser.add_argument('--scenario', type=str, default=None,
                        help='Sadece bu senaryoyu çalıştır (örn. S3). '
                             'Mevcut JSON\'daki diğer senaryolar korunur.')
    args = parser.parse_args()

    seeds = MC_SEEDS[:2] if args.quick else MC_SEEDS
    sc_filter = args.scenario.upper() if args.scenario else None

    active_scenarios = [(n, f) for n, f in SCENARIOS
                        if sc_filter is None or n == sc_filter]
    if sc_filter and not active_scenarios:
        print(f'Hata: senaryo "{sc_filter}" bulunamadı. Geçerliler: S1, S2, S3')
        return

    mode  = 'QUICK (2 tohum)' if args.quick else f'TAM ({len(seeds)} tohum)'
    if sc_filter:
        mode += f' — sadece {sc_filter}'
    total = len(active_scenarios) * len(NAVIGATORS) * len(seeds)

    print(f"\n{'='*55}")
    print(f"  Monte Carlo Deneyi — {mode}")
    print(f"  {len(active_scenarios)} senaryo × {len(NAVIGATORS)} navigator × "
          f"{len(seeds)} tohum = {total} koşturma")
    print(f"{'='*55}\n")

    results = run_all(seeds, active_scenarios)

    # Kısmi çalıştırmada mevcut JSON'u yükle, sadece değişen senaryoyu güncelle
    if sc_filter and os.path.exists(OUT_FILE):
        with open(OUT_FILE, 'r', encoding='utf-8') as f:
            existing = json.load(f)
        for sc_name in results:
            existing['results'][sc_name] = {
                nav: {
                    'runs':      [asdict(r) for r in runs],
                    'aggregate': aggregate_monte_carlo(runs),
                }
                for nav, runs in results[sc_name].items()
            }
        existing['meta']['seeds'] = seeds
        with open(OUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)
        print(f"\n  JSON güncellendi ({sc_filter}): {OUT_FILE}")
    else:
        print_summary(results, seeds, active_scenarios)
        save_json(results, seeds)

    print_summary(results, seeds, active_scenarios)


if __name__ == '__main__':
    main()
