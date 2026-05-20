"""EKF vs DR zaman-icinde RMSE teshisi."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s1

scenario = make_scenario_s1()
result = run_simulation(scenario, navigator='APF', seed=42, enable_mapping=False)

T     = result['true_states']
D     = result['dr_states']
E     = result['ekf_states']
times = result['times']

err_dr_pos  = np.sqrt((T[:,0]-D[:,0])**2 + (T[:,1]-D[:,1])**2)
err_ekf_pos = np.sqrt((T[:,0]-E[:,0])**2 + (T[:,1]-E[:,1])**2)

print("=== Zaman Kesitlerinde RMSE ===")
for t_max in [10, 30, 50, 67, 80, 100, 120]:
    if t_max > times[-1]:
        continue
    mask = times <= t_max
    rmse_dr  = np.sqrt(np.mean(err_dr_pos[mask]**2))
    rmse_ekf = np.sqrt(np.mean(err_ekf_pos[mask]**2))
    imp = (1 - rmse_ekf/rmse_dr) * 100 if rmse_dr > 0 else 0
    print(f"t<={t_max:3d}s | RMSE_DR={rmse_dr:.4f}m | RMSE_EKF={rmse_ekf:.4f}m | iyilesme={imp:+.1f}%")

goal = np.array(scenario.goal)
print("\n=== Hedefe Ilk Yaklasma (gercek konum < 0.5m) ===")
for i, pos in enumerate(T[:, :2]):
    d = np.linalg.norm(pos - goal)
    if d < 0.5:
        d_ekf = np.linalg.norm(E[i, :2] - goal)
        print(f"  t={times[i]:.1f}s  d_true={d:.3f}m  d_ekf={d_ekf:.3f}m")
        break
else:
    print("  Robot hic 0.5m icerisine girmedi (gercek konumdan)")

print("\n=== Son %30 Diliminde RMSE ===")
n = len(times)
last_30 = int(n * 0.7)
rmse_dr_late  = np.sqrt(np.mean(err_dr_pos[last_30:]**2))
rmse_ekf_late = np.sqrt(np.mean(err_ekf_pos[last_30:]**2))
imp_late = (1 - rmse_ekf_late/rmse_dr_late) * 100 if rmse_dr_late > 0 else 0
print(f"  t >= {times[last_30]:.0f}s")
print(f"  RMSE_DR_son%30  = {rmse_dr_late:.4f}m")
print(f"  RMSE_EKF_son%30 = {rmse_ekf_late:.4f}m")
print(f"  iyilesme        = {imp_late:+.1f}%")

print("\n=== EKF DR'i Ne Zaman Gecti? ===")
crossed = None
for i in range(1, n):
    if err_ekf_pos[i] > err_dr_pos[i] and err_ekf_pos[i-1] <= err_dr_pos[i-1]:
        crossed = i
        print(f"  t={times[i]:.1f}s adiminda EKF hatasi DR'i gecti "
              f"(err_ekf={err_ekf_pos[i]:.3f}m, err_dr={err_dr_pos[i]:.3f}m)")
if crossed is None:
    print("  EKF hic DR'i gecmedi (her zaman daha iyi)")

print(f"\n=== Ozet Son Adim ===")
print(f"  t={times[-1]:.1f}s  err_dr={err_dr_pos[-1]:.4f}m  err_ekf={err_ekf_pos[-1]:.4f}m")
