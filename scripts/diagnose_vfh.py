"""VFH salınım teshisi."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s1
from src.navigation.vfh import VFHNavigator
from src.sensors.lidar import Lidar
from src.core.robot import RobotState

scenario = make_scenario_s1()
result   = run_simulation(scenario, navigator='VFH', seed=42, enable_mapping=False)

times      = result['times']
states     = result['true_states']
ekf_states = result['ekf_states']
cmds       = result['commands']
goal       = np.array(scenario.goal)

# ---------------------------------------------------------------------------
print("=== Salınım Bölgesi Analizi (t=50-90s) ===")
for i in range(len(times)):
    if 50 <= times[i] <= 90 and i % 20 == 0:
        pos   = states[i, :2]
        d_goal = np.linalg.norm(pos - goal)
        v, omega = cmds[i]
        phi_goal = np.arctan2(goal[1] - pos[1], goal[0] - pos[0])
        delta    = phi_goal - states[i, 2]
        delta    = (delta + np.pi) % (2 * np.pi) - np.pi
        print(f"t={times[i]:.0f}s  pos=({pos[0]:.2f},{pos[1]:.2f})  "
              f"d_goal={d_goal:.2f}m  v={v:.3f}  omega={omega:+.3f}  "
              f"hedef_yonu(robot)={np.degrees(delta):+.0f}deg")

# ---------------------------------------------------------------------------
print("\n=== Omega Salınım Analizi ===")
omega_series = cmds[:, 1]
sign_changes = int(np.sum(omega_series[1:] * omega_series[:-1] < 0))
print(f"Toplam omega isaret degisimi: {sign_changes}")
print(f"(Cok yuksekse robot surekli saga-sola donuyor = salinım)")

# Sadece salınım bölgesinde (t=50-90s)
mask = (times >= 50) & (times <= 90)
idx_range = np.where(mask)[0]
if len(idx_range) > 1:
    omega_sub = omega_series[idx_range]
    sc_sub = int(np.sum(omega_sub[1:] * omega_sub[:-1] < 0))
    print(f"t=50-90s omega isaret degisimi: {sc_sub} / {len(omega_sub)} adim")

# ---------------------------------------------------------------------------
print("\n=== Engel (14,15) Yakinlik Analizi ===")
obs_center = np.array([14.0, 15.0])
for i in range(len(times)):
    if 50 <= times[i] <= 90 and i % 30 == 0:
        pos   = states[i, :2]
        d_obs = np.linalg.norm(pos - obs_center)
        print(f"t={times[i]:.0f}s  engel(14,15) mesafe={d_obs:.2f}m  "
              f"pos=({pos[0]:.2f},{pos[1]:.2f})")

# ---------------------------------------------------------------------------
print("\n=== VFH Karar Analizi (t=70s) ===")
idx_70 = int(np.argmin(np.abs(times - 70.0)))
s70    = states[idx_70]
e70    = ekf_states[idx_70]

# VFH EKF pozunu kullanır
ekf_pose_70  = RobotState(x=e70[0], y=e70[1], theta=e70[2])
true_pose_70 = RobotState(x=s70[0], y=s70[1], theta=s70[2])

print(f"t={times[idx_70]:.1f}s")
print(f"  True poz : ({s70[0]:.2f}, {s70[1]:.2f}, {np.degrees(s70[2]):.0f}deg)")
print(f"  EKF poz  : ({e70[0]:.2f}, {e70[1]:.2f}, {np.degrees(e70[2]):.0f}deg)")

rng  = np.random.default_rng(42)
lidar = Lidar(rng=rng)
scan_raw  = lidar.scan(true_pose_70, scenario.obstacles)
scan_filt = Lidar.filter(scan_raw)

vfh   = VFHNavigator(scenario.goal)
H     = vfh.build_histogram(scan_filt)
H_b   = vfh.binarize_histogram(H)
vals  = vfh.find_valleys(H_b)
k_star = vfh.select_target_sector(H_b, vals, ekf_pose_70)

print(f"  Bloke sektor: {int(H_b.sum())}/72")
print(f"  Vadi sayisi : {len(vals)}  => {vals[:5]}{'...' if len(vals)>5 else ''}")
print(f"  k_star      : {k_star}")
if k_star is not None:
    target_deg = np.degrees(k_star * (2 * np.pi / 72) - np.pi)
    print(f"  Hedef yon (robot cercevesi): {target_deg:+.0f}deg")
    phi_goal = np.arctan2(goal[1] - s70[1], goal[0] - s70[0])
    delta_true = np.degrees((phi_goal - s70[2] + np.pi) % (2 * np.pi) - np.pi)
    print(f"  Gercek hedef yonu (robot):  {delta_true:+.0f}deg")
    print(f"  Sapma: {abs(target_deg - delta_true):.0f}deg")

# ---------------------------------------------------------------------------
print("\n=== VFH Karar Analizi (t=80s, en yakin an) ===")
idx_80 = int(np.argmin(np.abs(times - 80.0)))
s80    = states[idx_80]
e80    = ekf_states[idx_80]

ekf_pose_80  = RobotState(x=e80[0], y=e80[1], theta=e80[2])
true_pose_80 = RobotState(x=s80[0], y=s80[1], theta=s80[2])
d80 = np.linalg.norm(s80[:2] - goal)
print(f"t={times[idx_80]:.1f}s  d_true={d80:.2f}m  "
      f"True=({s80[0]:.2f},{s80[1]:.2f})  EKF=({e80[0]:.2f},{e80[1]:.2f})")

scan_raw2  = lidar.scan(true_pose_80, scenario.obstacles)
scan_filt2 = Lidar.filter(scan_raw2)
vfh2   = VFHNavigator(scenario.goal)
H2     = vfh2.build_histogram(scan_filt2)
H_b2   = vfh2.binarize_histogram(H2)
vals2  = vfh2.find_valleys(H_b2)
k_star2 = vfh2.select_target_sector(H_b2, vals2, ekf_pose_80)

print(f"  Bloke sektor: {int(H_b2.sum())}/72  Vadi: {len(vals2)}")
if k_star2 is not None:
    target_deg2 = np.degrees(k_star2 * (2 * np.pi / 72) - np.pi)
    phi_goal2   = np.arctan2(goal[1] - s80[1], goal[0] - s80[0])
    delta_true2 = np.degrees((phi_goal2 - s80[2] + np.pi) % (2 * np.pi) - np.pi)
    print(f"  k_star={k_star2}  hedef_yon={target_deg2:+.0f}deg  "
          f"gercek_hedef={delta_true2:+.0f}deg  sapma={abs(target_deg2-delta_true2):.0f}deg")
    v2, w2 = cmds[idx_80]
    print(f"  Komut: v={v2:.3f}  omega={w2:+.3f}")

# ---------------------------------------------------------------------------
print("\n=== En Yakin Gelen 10 An ===")
d_series = np.linalg.norm(states[:, :2] - goal, axis=1)
top10 = np.argsort(d_series)[:10]
for idx in sorted(top10):
    print(f"  t={times[idx]:.1f}s  d={d_series[idx]:.3f}m  "
          f"pos=({states[idx,0]:.2f},{states[idx,1]:.2f})  "
          f"v={cmds[idx,0]:.3f}  omega={cmds[idx,1]:+.3f}")
