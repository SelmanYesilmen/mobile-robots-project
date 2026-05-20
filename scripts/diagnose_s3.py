"""S3 senaryosunda APF robotunun U-tuzağına girip girmediğini incele."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s3

scenario = make_scenario_s3()
result = run_simulation(scenario, navigator='APF', seed=42, enable_mapping=False)

T     = result['true_states']   # (N, 3)
times = result['times']

# U-tuzağı iç bölge: U kolları arasındaki boşluk
u_zone_x = (9.5, 12.5)
u_zone_y = (3.0, 7.0)

entered_u          = False
min_dist_to_u_center = np.inf
u_center           = np.array([11.0, 5.0])

for i, state in enumerate(T):
    x, y = state[0], state[1]
    d = np.linalg.norm([x - u_center[0], y - u_center[1]])
    if d < min_dist_to_u_center:
        min_dist_to_u_center = d

    if u_zone_x[0] <= x <= u_zone_x[1] and u_zone_y[0] <= y <= u_zone_y[1]:
        entered_u = True
        print(f"t={times[i]:.1f}s: U-tuzagi icinde! pos=({x:.2f},{y:.2f})")

print(f"\nRobot U-tuzagina girdi mi? {'EVET' if entered_u else 'HAYIR'}")
print(f"U merkezine en yakin mesafe: {min_dist_to_u_center:.2f}m")
print(f"Robot yolu: baslangic=({T[0,0]:.1f},{T[0,1]:.1f}) -> "
      f"bitis=({T[-1,0]:.1f},{T[-1,1]:.1f})")

print(f"\nRobot y araligi: min={T[:,1].min():.2f}, max={T[:,1].max():.2f}")
print("(U kollari y=3-7 arasi; robot y>7 veya y<3'ten dolastiysa U'yu bypass etti)")

# Ek: robotun x-y koordinatlarını adım adım özetle (her 50 adım)
print("\n--- Yol Ozeti (her 50 adim) ---")
for i in range(0, len(T), 50):
    x, y = T[i, 0], T[i, 1]
    v, w = result['commands'][i]
    print(f"  t={times[i]:.1f}s  pos=({x:.2f},{y:.2f})  v={v:.2f}  omega={w:+.2f}")
