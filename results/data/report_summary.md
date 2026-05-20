# Rapor Ham Veri Özeti

*Bu dosya `scripts/export_report_data.py` tarafından otomatik üretilmiştir.*
*Tüm sayılar monte_carlo_results.json ve canlı simülasyondan türetilmiştir.*

---

## 1. Monte Carlo Tam Tablosu (60 koşturma: 3×2×10)

Tohumlar: 42, 123, 456, 789, 1024, 2048, 4096, 8192, 16384, 32768

| Senaryo | Nav | Başarı | t_goal mean±std (s) | path_len mean±std (m) | RMSE_EKF mean±std (m) | RMSE_DR mean±std (m) | MAE_EKF (m) | MAE_DR (m) | min_obs_dist (m) | EKF iyil. % | rms_omega |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | APF | 10/10 | 70.5±1.0 | 24.93±0.12 | 0.0948±0.0318 | 0.2454±0.1737 | 0.0843 | 0.2030 | 1.420 | +61.4% | 0.799 |
| S1 | VFH | 10/10 | 60.4±2.8 | 24.71±0.12 | 0.0767±0.0276 | 0.2323±0.1469 | 0.0684 | 0.1876 | 0.701 | +67.0% | 0.293 |
| S2 | APF | 0/10 | 120.0±0.0 | 10.79±0.26 | 0.0954±0.0381 | 0.1009±0.0499 | 0.0855 | 0.0909 | 1.427 | +5.4% | 1.391 |
| S2 | VFH | 10/10 | 38.1±0.3 | 16.32±0.09 | 0.0629±0.0280 | 0.1255±0.0838 | 0.0554 | 0.1056 | 0.814 | +49.9% | 0.270 |
| S3 | APF | 0/10 | 120.0±0.0 | 7.23±0.25 | 0.1154±0.0450 | 0.1042±0.0353 | 0.1017 | 0.0898 | 1.385 | -10.8% | 1.471 |
| S3 | VFH | 10/10 | 33.0±0.1 | 13.77±0.05 | 0.0700±0.0189 | 0.1096±0.0555 | 0.0640 | 0.0931 | 1.194 | +36.1% | 0.319 |

**Not:** APF S2/S3 başarısız → t_goal=120.0s (timeout), hareketsiz robot.
EKF iyileşme % = (RMSE_DR − RMSE_EKF) / RMSE_DR × 100

---

## 2. Gürültü Dayanıklılık Tablosu (S1 + VFH, 5 tohum)

Tohumlar: 42, 123, 456, 789, 1024  |  noise_robustness_study.py çıktısından

| Gürültü çarpanı | RMSE_DR mean (m) | RMSE_EKF mean (m) | EKF iyil. % | Başarı |
|---|---|---|---|---|
| 0.5× | 0.1286 | 0.0417 | +67.5% | 5/5 (%100) |
| 1.0× (nominal) | 0.1928 | 0.0909 | +52.9% | 5/5 (%100) |
| 2.0× | 0.3867 | 0.2272 | +41.3% | 5/5 (%100) |
| 5.0× | 1.7879 | 0.4473 | +75.0% | 5/5 (%100) |

**Not:** VFH tüm gürültü seviyelerinde %100 başarı. 5× gürültüde bile EKF RMSE < 0.45m.

---

## 3. Tek Koşturma Detayları (seed=42, S1 senaryosu)

*G2, G4, G5, G7, G9 figürlerinde kullanılan koşturmalar.*

### S1 / APF (seed=42)

| Metrik | Değer |
|--------|-------|
| Başarı | Evet |
| t_goal | 70.6 s |
| Yol uzunluğu | 24.993 m |
| RMSE_pos_DR | 0.1544 m |
| RMSE_pos_EKF | 0.1009 m |
| MAE_pos_DR | 0.1388 m |
| MAE_pos_EKF | 0.0883 m |
| RMSE_theta_DR | 0.0252 rad |
| RMSE_theta_EKF | 0.0201 rad |
| max_error_DR | 0.2768 m |
| max_error_EKF | 0.1951 m |
| EKF iyileşme % | +34.7% |
| min_obstacle_dist | 1.414 m |
| rms_omega | 0.8034 rad/s |
| Son GT konumu | (17.693, 17.868) m |
| Son EKF konumu | (17.527, 17.943) m |
| GT→hedef uzaklığı | 0.3339 m |
| EKF→hedef uzaklığı | 0.4760 m |

### S1 / VFH (seed=42)

| Metrik | Değer |
|--------|-------|
| Başarı | Evet |
| t_goal | 62.8 s |
| Yol uzunluğu | 24.666 m |
| RMSE_pos_DR | 0.1718 m |
| RMSE_pos_EKF | 0.0625 m |
| MAE_pos_DR | 0.1407 m |
| MAE_pos_EKF | 0.0558 m |
| RMSE_theta_DR | 0.0220 rad |
| RMSE_theta_EKF | 0.0154 rad |
| max_error_DR | 0.3570 m |
| max_error_EKF | 0.1320 m |
| EKF iyileşme % | +63.6% |
| min_obstacle_dist | 0.698 m |
| rms_omega | 0.3002 rad/s |
| Son GT konumu | (17.840, 17.579) m |
| Son EKF konumu | (17.788, 17.571) m |
| GT→hedef uzaklığı | 0.4500 m |
| EKF→hedef uzaklığı | 0.4780 m |

---

## 4. Sistem Parametreleri (config.py)

### Simülasyon
| Parametre | Değer |
|-----------|-------|
| DT (zaman adımı) | 0.1 s |
| MAX_SIM_TIME | 60.0 s (S1 default; S2/S3=120.0 s) |
| WORLD_SIZE | 20×20 m |
| ROBOT_RADIUS | 0.2 m |
| V_MAX | 0.5 m/s |
| OMEGA_MAX | 1.5 rad/s |
| GOAL_TOLERANCE | 0.5 m |

### LiDAR
| Parametre | Değer |
|-----------|-------|
| N_RAYS | 180 |
| Açı çözünürlüğü | 2° (ANGLE_RES = 2π/180) |
| D_MIN / D_MAX | 0.1 / 5.0 m |
| SIGMA_D (Gauss) | 0.02 m |
| P_OUTLIER | 0.02 |
| Medyan filtre penceresi | 5 ışın |

### IMU & Encoder
| Parametre | Değer |
|-----------|-------|
| IMU_SIGMA_THETA | 0.03 rad |
| ENCODER_SIGMA_V | 0.05 m/s |
| ENCODER_SIGMA_OMEGA | 0.02 rad/s |

### EKF
| Parametre | Değer |
|-----------|-------|
| P0 | diag(0.01, 0.01, 0.01) |
| Q (süreç gürültüsü) | encoder σ²'lerinden türetilir |
| R (ölçüm gürültüsü) | IMU_SIGMA_THETA² = 9×10⁻⁴ |

### APF
| Parametre | Değer |
|-----------|-------|
| K_ATT | 1.0 |
| K_REP | 100.0 |
| D_0 (itici etki yarıçapı) | 1.5 m |
| D_GOAL_STAR | 2.0 m |
| K_OMEGA | 2.0 |
| F_REF | 2.0 |
| STUCK_THRESHOLD | 10 adım |
| F_KICK | 3.0 |

### VFH+
| Parametre | Değer |
|-----------|-------|
| N_SECTORS | 72 (5° çözünürlük) |
| SAFETY_MARGIN | 0.3 m |
| TAU_LOW / TAU_HIGH | 1.0 / 4.0 |
| S_MAX (geniş vadi eşiği) | 16 sektör (80°) |
| K_OMEGA | 2.0 |

### Occupancy Grid
| Parametre | Değer |
|-----------|-------|
| Çözünürlük | 0.1 m/hücre |
| L_OCC / L_FREE | +0.847 / −0.847 |
| L_MIN / L_MAX | −5.0 / +5.0 |

---

## 5. Test Özeti

**Toplam: 116 / 116 test geçiyor (pytest)**

| Dosya | Test sayısı |
|-------|-------------|
| test_apf.py | 10 |
| test_dead_reckoning.py | 4 |
| test_ekf.py | 10 |
| test_lidar.py | 16 |
| test_main.py | 5 |
| test_metrics.py | 11 |
| test_occupancy_grid.py | 9 |
| test_robot.py | 6 |
| test_scenarios.py | 16 |
| test_sensors.py | 8 |
| test_vfh.py | 12 |
| test_visualization.py | 9 |
| **TOPLAM** | **116** |

---

## 6. Görsel Listesi (G1–G10)

Tüm dosyalar `results/figures/` içinde.

| Dosya | Senaryo | İçerik |
|-------|---------|--------|
| G1_environment.png | S1 | Ortam haritası: engeller, başlangıç, hedef |
| G1_environment_S2.png | S2 | Dar geçit ortam haritası |
| G1_environment_S3.png | S3 | U-tuzağı ortam haritası |
| G2_path_comparison_APF.png | S1 | APF yolu: GT / DR / EKF karşılaştırması |
| G2_path_comparison_VFH.png | S1 | VFH yolu: GT / DR / EKF karşılaştırması |
| G3_lidar_raw_vs_filtered.png | S1 | Polar: ham LiDAR vs medyan filtrelenmiş |
| G4_localization_time_series.png | S1/VFH | x(t), y(t), θ(t) zaman serisi |
| G5_error_time_series_APF.png | S1/APF | DR vs EKF konum hatası zaman serisi |
| G5_error_time_series_VFH.png | S1/VFH | DR vs EKF konum hatası zaman serisi |
| G6_occupancy_grid_evolution.png | S1/VFH | Grid evrimi: t=0, t_orta, t_son |
| G7_comparison_S1.png | S1 | APF (sol) vs VFH (sağ) yan yana yol |
| G7_comparison_S2.png | S2 | APF lokal minimum X işareti, VFH başarı |
| G7_comparison_S3.png | S3 | APF U-girişinde takılı, VFH U'yu aşıyor |
| G8_monte_carlo_summary.png | S1/S2/S3 | Başarı oranı + RMSE_EKF bar chart |
| G9_covariance_ellipses.png | S1/VFH | EKF 2σ kovaryans elipsleri yol boyunca |
| G10_noise_robustness.png | S1/VFH | RMSE vs gürültü çarpanı (0.5×–5×) |
