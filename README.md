# LiDAR Tabanlı Otonom Navigasyon (Sensör Füzyonu + Lokalizasyon)

2B simülasyon ortamında LiDAR tabanlı sensör füzyonu, EKF lokalizasyonu, APF ve VFH+ reaktif navigatörler ile Monte Carlo değerlendirme çerçevesi içeren kapsamlı bir otonom robot navigasyon projesi. Üç farklı zorluk senaryosunda APF ve VFH+ navigatörlerin karşılaştırmalı analizi yapılmıştır.

---

## Özellikler

- **2B Simülasyon Ortamı** — 20×20 m dünya, daire ve dikdörtgen engeller, 3 zorluk senaryosu (10+ engel)
- **LiDAR Simülatörü** — 180 ışın, 360° kapsama, Gauss gürültüsü + aykırı değer modeli, medyan filtreleme
- **EKF Sensör Füzyonu** — Tekerlek encoder (v, ω) ve IMU (θ) ölçümlerinin Extended Kalman Filter ile birleştirilmesi
- **Dead Reckoning Baseline** — EKF ile yan yana hata karşılaştırması (RMSE, MAE, maksimum hata)
- **İki Navigatör: APF ve VFH+** — Yapay Potansiyel Alan (lokal minimum kaçış mekanizmalı) ve Vektör Alan Histogramı (histerezis + vadi seçimi)
- **Occupancy Grid Haritalama** — Log-odds güncelleme, 0.1 m/hücre çözünürlük, keşif oranı takibi
- **Monte Carlo Deney Çerçevesi** — 60 koşturma (3 senaryo × 2 navigatör × 10 tohum), JSON çıktı, istatistiksel özet

---

## Senaryolar

| ID | Ad | Başlangıç | Hedef | Özellik |
|----|----|-----------|-------|---------|
| S1 | Standart Depo | (2, 2, 45°) | (18, 18) | 10 karışık engel, temel navigatör karşılaştırması |
| S2 | Dar Geçit | (2, 10, 0°) | (18, 10) | 4 duvar + 6 daire, APF lokal minimum testi |
| S3 | U-Tuzağı | (11, 3, 90°) | (11, 14) | U şekilli engel, itici alan yerel minimum |

---

## Sonuçların Özeti

### Monte Carlo (60 koşturma, 10 tohum)

| Senaryo | Navigatör | Başarı | t_goal ort±std (s) | RMSE_EKF ort±std (m) | EKF iyileşme |
|---------|-----------|--------|--------------------|----------------------|--------------|
| S1 | APF | **10/10** | 70.5 ± 1.0 | 0.095 ± 0.032 | +45.1% |
| S1 | VFH | **10/10** | 60.4 ± 2.8 | 0.077 ± 0.028 | +55.7% |
| S2 | APF | **0/10** | 120.0 ± 0.0 | 0.095 ± 0.038 | −3.7% |
| S2 | VFH | **10/10** | 38.1 ± 0.3 | 0.063 ± 0.028 | +35.1% |
| S3 | APF | **0/10** | 120.0 ± 0.0 | 0.115 ± 0.045 | −10.8% |
| S3 | VFH | **10/10** | 33.0 ± 0.1 | 0.070 ± 0.019 | +23.9% |

**Ana bulgu:** VFH tüm senaryolarda %100 başarı. APF dar geçit (S2) ve U-tuzağı (S3) senaryolarında lokal minimuma düşerek başarısız oluyor. EKF hareketsiz robotlarda negatif iyileşme gösteriyor — IMU avantajı harekete bağlı.

### Gürültü Dayanıklılığı (S1 + VFH, 5 tohum)

| Gürültü çarpanı | RMSE_DR (m) | RMSE_EKF (m) | EKF iyileşme | Başarı |
|-----------------|-------------|--------------|--------------|--------|
| 0.5× | 0.129 | 0.042 | +67.5% | %100 |
| 1.0× (nominal) | 0.193 | 0.091 | +52.7% | %100 |
| 2.0× | 0.387 | 0.227 | +41.4% | %100 |
| 5.0× | 1.788 | 0.447 | **+75.0%** | %100 |

---

## Klasör Yapısı

```
mobile_robots_project/
├── src/
│   ├── analysis/
│   │   └── metrics.py              # RunMetrics, RMSE, MAE, Monte Carlo toplulaştırma
│   ├── core/
│   │   ├── robot.py                # Robot kinematik modeli (diferansiyel sürüş)
│   │   └── utils.py                # wrap_angle, log-odds dönüşümleri
│   ├── localization/
│   │   ├── dead_reckoning.py       # Ölü hesaplama lokalizasyonu
│   │   └── ekf.py                  # Extended Kalman Filter (Encoder + IMU)
│   ├── mapping/
│   │   └── occupancy_grid.py       # Log-odds occupancy grid haritalama
│   ├── navigation/
│   │   ├── apf.py                  # Yapay Potansiyel Alan navigatörü
│   │   └── vfh.py                  # VFH+ reaktif navigatör
│   ├── scenarios/
│   │   ├── definitions.py          # S1, S2, S3 + engel veri yapıları
│   │   └── validation.py           # validate_scenario, point_in_obstacle
│   ├── sensors/
│   │   ├── encoder.py              # Tekerlek encoder simülatörü
│   │   ├── imu.py                  # IMU yönelim sensörü simülatörü
│   │   └── lidar.py                # 2B LiDAR + medyan filtreleme
│   ├── visualization/
│   │   ├── plots.py                # G1–G9 grafik fonksiyonları
│   │   └── styles.py               # Eksen ve stil yardımcıları
│   ├── config.py                   # Tüm sabitler (DT, gürültü, VFH/APF parametreleri)
│   └── main.py                     # run_simulation() orkestratörü
├── tests/                          # 116 pytest testi (12 dosya)
│   ├── test_apf.py
│   ├── test_dead_reckoning.py
│   ├── test_ekf.py
│   ├── test_lidar.py
│   ├── test_main.py
│   ├── test_metrics.py
│   ├── test_occupancy_grid.py
│   ├── test_robot.py
│   ├── test_scenarios.py
│   ├── test_sensors.py
│   ├── test_vfh.py
│   └── test_visualization.py
├── scripts/
│   ├── generate_figures.py         # G1–G6 ana görseller
│   ├── generate_report_figures.py  # G7–G9 rapor görselleri
│   ├── run_monte_carlo.py          # 60 koşturma Monte Carlo (--quick, --scenario)
│   ├── noise_robustness_study.py   # G10 gürültü dayanıklılık analizi
│   ├── diagnose_vfh.py             # VFH hata ayıklama scripti
│   └── diagnose_s3.py              # S3 tuzak analizi scripti
├── results/
│   ├── figures/                    # G1–G10 PNG görselleri
│   └── data/
│       └── monte_carlo_results.json
├── requirements.txt
└── README.md
```

---

## Kurulum

```bash
# depoyu klonla
git clone <repo-url>
cd mobile_robots_project

# bağımlılıkları yükle
pip install -r requirements.txt
```

---

## Kullanım

```bash
# testleri çalıştır (116 test)
python -m pytest

# tek koşturma (S1, VFH navigatörü)
python -c "
from src.main import run_simulation
from src.scenarios.definitions import make_scenario_s1
r = run_simulation(make_scenario_s1(), navigator='VFH', seed=42)
print('Başarı:', r['success'], '| t:', r['time_to_goal'], 's')
"

# ana simülasyon görselleri (G1–G6)
python scripts/generate_figures.py

# rapor görselleri (G7–G9)
python scripts/generate_report_figures.py

# gürültü dayanıklılık analizi (G10)
python scripts/noise_robustness_study.py

# Monte Carlo — tam 60 koşturma (~8 dakika)
python scripts/run_monte_carlo.py

# Monte Carlo — hızlı test (12 koşturma, ~2 dakika)
python scripts/run_monte_carlo.py --quick

# Monte Carlo — tek senaryo
python scripts/run_monte_carlo.py --scenario S2
```

---

## Görseller

Tüm görseller `results/figures/` klasöründedir.

| Dosya | İçerik |
|-------|--------|
| `G1_environment.png` | S1 ortam haritası |
| `G1_environment_S2.png` | S2 dar geçit haritası |
| `G1_environment_S3.png` | S3 U-tuzağı haritası |
| `G2_path_comparison_APF.png` | S1 — APF yolu (GT / DR / EKF) |
| `G2_path_comparison_VFH.png` | S1 — VFH yolu (GT / DR / EKF) |
| `G3_lidar_raw_vs_filtered.png` | Ham ve filtrelenmiş LiDAR (polar) |
| `G4_localization_time_series.png` | x(t), y(t), θ(t) zaman serisi |
| `G5_error_time_series_APF.png` | APF — DR vs EKF hata zaman serisi |
| `G5_error_time_series_VFH.png` | VFH — DR vs EKF hata zaman serisi |
| `G6_occupancy_grid_evolution.png` | Occupancy grid evrimi (3 snapshot) |
| `G7_comparison_S1.png` | APF vs VFH yan yana — S1 |
| `G7_comparison_S2.png` | APF vs VFH yan yana — S2 |
| `G7_comparison_S3.png` | APF vs VFH yan yana — S3 |
| `G8_monte_carlo_summary.png` | Monte Carlo başarı + RMSE bar chart |
| `G9_covariance_ellipses.png` | EKF kovaryans elipsleri (2σ) |
| `G10_noise_robustness.png` | RMSE vs gürültü çarpanı |

### S2 — APF vs VFH (Dar Geçit)

![G7 S2 Karşılaştırması](./results/figures/G7_comparison_S2.png)

*APF (sol): dar geçit girişinde lokal minimuma düşüyor, 120s boyunca hareket edemiyor.*
*VFH (sağ): 38s'de hedefe ulaşıyor.*

### Monte Carlo Özet

![G8 Monte Carlo](./results/figures/G8_monte_carlo_summary.png)

*VFH her senaryoda %100 başarı. APF S2 ve S3'te tamamen başarısız.*

---

## Test Durumu

```
116 / 116 test geçiyor  ✓
──────────────────────────────────
test_apf.py              10 test
test_dead_reckoning.py    4 test
test_ekf.py              10 test
test_lidar.py            16 test
test_main.py              5 test
test_metrics.py          11 test
test_occupancy_grid.py    9 test
test_robot.py             6 test
test_scenarios.py        16 test
test_sensors.py           8 test
test_vfh.py              12 test
test_visualization.py     9 test
```

---

## Yöntemler

- **EKF (Extended Kalman Filter):** Encoder odometri tahmin adımı, IMU yönelim ölçümüyle güncelleme adımı. Robot hareket ettiğinde DR'ye kıyasla anlamlı lokalizasyon iyileşmesi sağlıyor; APF'nin lokal minimuma düştüğü (hareketsiz) durumlarda iyileşme gözlemlenmeyebilir.
- **APF (Yapay Potansiyel Alan):** Hedefe çekici kuvvet, engellere itici kuvvet. Dar geçit ve U-tuzağında lokal minimuma düşmesi klasik bir sınırlama; random kick mekanizması S1'de başarılı ancak S2/S3'te yetersiz kalıyor.
- **VFH+ (Vektör Alan Histogramı):** Polar engel yoğunluk histogramı, histerezisli ikili eşikleme, açık sektör (vadi) seçimi. Tüm senaryolarda kararlı ve hızlı; APF'nin başarısız olduğu S2/S3'te 10/10 başarı.
- **Occupancy Grid:** Log-odds güncelleme ile EKF pozu üzerinden LiDAR taramalarını haritaya işliyor; S1'de %60 keşif oranına ulaşıyor.

---

## Yapay Zeka Kullanım Beyanı

Bu projede iki ayrı Claude aracı kullanılmıştır:

### a) Claude — Web Arayüzü (Anthropic)

Proje genelinde matematiksel ve mimari düzeyde kullanıldı:

- Proje mimarisi ve modül tasarımı
- Matematiksel model türetimi (EKF Jacobian'ları, APF/VFH kuvvet denklemleri)
- Teknik şartname (PROJECT_SPEC.md) hazırlığı
- Monte Carlo deney tasarımı ve sonuç yorumlama

### b) Claude Code — Sonnet 4.6 (Anthropic)

Python implementasyonu düzeyinde kullanıldı:

| Bölüm | Kullanım |
|-------|----------|
| `src/navigation/vfh.py` | VFH+ algoritması implementasyonu ve hata ayıklaması |
| `src/navigation/apf.py` | APF lokal minimum kaçış mekanizması |
| `src/localization/ekf.py` | EKF tahmin ve güncelleme adımları |
| `src/analysis/metrics.py` | RunMetrics, Monte Carlo toplulaştırma |
| `tests/` | 116 pytest testi |
| `scripts/` | Simülasyon, görselleştirme ve Monte Carlo scriptleri |

### Öğrencinin Katkıları

- Senaryo tasarımı (3 senaryo, engel koordinatları, zorluk kademelendirmesi)
- EKF Jacobian'larının ve APF/VFH denklemlerinin matematiksel doğrulanması
- Kod testlerinin çalıştırılması, hataların tespit edilmesi ve çözüm yönlendirilmesi
- Monte Carlo sonuçlarının yorumlanması ve raporlanması
- Tüm mimari ve parametre kararlarının onaylanması (EKF parametreleri, VFH eşikleri vb.)

Tüm kod çıktıları öğrenci tarafından incelenmiş ve doğrulanmıştır.

---

## Yazar

**Selman Yeşilmen**
Mobil Robotlar Dersi — 2025–2026
