"""Tüm sabitler tek dosyada. Diğer modüller buradan import eder."""
import numpy as np

# === Simülasyon ===
DT = 0.1                    # Zaman adımı [s]
MAX_SIM_TIME = 60.0         # Maksimum simülasyon süresi [s]
WORLD_SIZE = (20.0, 20.0)   # Dünya boyutu [m, m]

# === Robot ===
ROBOT_RADIUS = 0.2          # [m]
V_MAX = 0.5                 # [m/s]
OMEGA_MAX = 1.5             # [rad/s]
GOAL_TOLERANCE = 0.5        # [m]
NEAR_GOAL_DURATION = 5.0    # [s] Yakın bölgede beklenen süre (convergence)

# === LiDAR ===
LIDAR_N_RAYS = 180
LIDAR_ANGLE_RES = np.deg2rad(2.0)    # 2 derece
LIDAR_D_MIN = 0.1           # [m]
LIDAR_D_MAX = 5.0           # [m]
LIDAR_SIGMA_D = 0.02        # [m] Gauss gürültü standart sapması
LIDAR_P_OUTLIER = 0.02      # Aykırı değer olasılığı
LIDAR_RANGE_THRESHOLD = 0.95  # d_i > 0.95 * d_max ise "menzil dışı"

# === IMU ===
IMU_SIGMA_THETA = 0.03      # [rad]

# === Encoder ===
ENCODER_SIGMA_V = 0.05      # [m/s]
ENCODER_SIGMA_OMEGA = 0.02  # [rad/s]

# === EKF ===
EKF_P0 = np.diag([0.01, 0.01, 0.01])  # Başlangıç kovaryansı

# === Occupancy Grid ===
GRID_RESOLUTION = 0.1       # [m/hücre]
L_OCC = 0.847               # log(0.7/0.3)
L_FREE = -0.847             # log(0.3/0.7)
L_0 = 0.0                   # Prior
L_MIN = -5.0
L_MAX = 5.0

# === APF ===
APF_K_ATT = 1.0
APF_K_REP = 100.0
APF_D_0 = 1.5               # İtici alan etki yarıçapı [m]
APF_D_GOAL_STAR = 2.0       # Çekici alan geçiş eşiği [m]
APF_K_OMEGA = 2.0
APF_F_REF = 2.0             # K_ATT * D_GOAL_STAR — açık alanda V_MAX'a ulaşmak için
APF_STUCK_THRESHOLD = 10    # Yerel minimum tespiti için adım sayısı
APF_F_MIN = 0.1             # Yerel minimum tespit eşiği
APF_F_KICK = 3.0            # Random kick büyüklüğü

# === VFH+ ===
VFH_N_SECTORS = 72          # 5° çözünürlük
VFH_SECTOR_RES = 2 * np.pi / VFH_N_SECTORS
VFH_SAFETY_MARGIN = 0.3     # [m]
VFH_TAU_LOW = 1.0
VFH_TAU_HIGH = 4.0
VFH_S_MAX = 16              # Geniş/dar vadi sınırı [sektör]
VFH_K_OMEGA = 2.0

# === Monte Carlo ===
MC_SEEDS = [42, 123, 456, 789, 1024, 2048, 4096, 8192, 16384, 32768]

# === Görselleştirme ===
FIGURE_DPI = 150
COLOR_TRUE = '#000000'       # Siyah
COLOR_DR = '#888888'         # Gri
COLOR_EKF = '#1f77b4'        # Mavi
COLOR_OBSTACLE = '#444444'   # Koyu gri
COLOR_START = '#2ca02c'      # Yeşil
COLOR_GOAL = '#d62728'       # Kırmızı
