# PROJECT_SPEC.md
## Mobil Robotlar Projesi: LiDAR Tabanlı Otonom Navigasyon (2B Simülasyon)

> **Bu doküman**, Mobil Robotlar dersi için yapılacak Sensör Füzyonu ve Lokalizasyon Tabanlı Otonom Navigasyon projesinin **tam teknik şartnamesidir**. Claude Code'a verilecek olan referans dokümandır.
>
> **Hedef kitle**: Claude Code (implementation) ve Selman (doğrulama, rapor).
>
> **Dil notu**: Spec Türkçedir. Kod, değişken isimleri ve dosya isimleri İngilizcedir.

---

## İçindekiler

1. [Genel Bakış](#1-genel-bakış)
2. [Mimari ve Veri Akışı](#2-mimari-ve-veri-akışı)
3. [Klasör/Dosya Yapısı](#3-klasördosya-yapısı)
4. [Ortak Tanımlar ve Yardımcı Fonksiyonlar](#4-ortak-tanımlar-ve-yardımcı-fonksiyonlar)
5. [Robot Modeli (`robot.py`)](#5-robot-modeli-robotpy)
6. [Sensör Modülleri (`sensors/`)](#6-sensör-modülleri-sensors)
7. [Lokalizasyon (`localization/`)](#7-lokalizasyon-localization)
8. [Haritalama (`mapping/occupancy_grid.py`)](#8-haritalama-mappingoccupancy_gridpy)
9. [Navigasyon (`navigation/`)](#9-navigasyon-navigation)
10. [Senaryolar (`scenarios/`)](#10-senaryolar-scenarios)
11. [Metrikler ve Analiz (`analysis/`)](#11-metrikler-ve-analiz-analysis)
12. [Görselleştirme (`visualization/`)](#12-görselleştirme-visualization)
13. [Orkestratör (`main.py`)](#13-orkestratör-mainpy)
14. [Test ve Doğrulama](#14-test-ve-doğrulama)
15. [Debug Rehberi](#15-debug-rehberi)
16. [Sanity Check Değerleri](#16-sanity-check-değerleri)
17. [Tekrarlanabilirlik](#17-tekrarlanabilirlik)
18. [Implementation Sırası](#18-implementation-sırası)
19. [AI Kullanım Beyanı Şablonu](#19-ai-kullanım-beyanı-şablonu)
20. [Teslim Listesi](#20-teslim-listesi)

---

## 1. Genel Bakış

### 1.1 Proje Amacı

Python ile 2 boyutlu simülasyon ortamında çalışan, LiDAR tabanlı, sensör füzyonlu, otonom mobil robot navigasyon sistemi geliştirmek.

**Senaryo**: Depo içi paket teslimatı. Robot, başlangıç noktasından (A) hedef noktasına (B) ulaşmak için en az 10 engelin bulunduğu ortamda hareket eder. Engelleri önceden bilmez, LiDAR ile algılar.

### 1.2 Ödev Gereksinimlerinin Karşılanması

| Ödev Maddesi | Spec Bölümü |
|---|---|
| 2B ortam, ≥10 engel | §10 (Senaryolar) |
| Başlangıç ve hedef noktaları | §10 |
| Sensör gürültüsü | §6 (Sensörler) |
| LiDAR işleme, mesafe eşikleme | §6.1, §9 |
| Sensör füzyonu (en az 2 sensör + Kalman) | §7 (Encoder + IMU → EKF) |
| Dead reckoning + füzyon karşılaştırması | §7.1, §7.2 |
| Non-holonomic robot modeli | §5 |
| Hedefe ulaşma + engelden kaçınma | §9 (APF, VFH+) |
| Ortam haritası görseli | §12 (G1) |
| Yol planı görseli (planlanan vs gerçek) | §12 (G2) |
| LiDAR ham vs filtrelenmiş görseli | §12 (G3) |
| Lokalizasyon zaman serisi | §12 (G4) |
| Hata analizi + RMSE/MAE | §11, §12 (G5) |

### 1.3 Teknoloji Yığını

| Bileşen | Seçim | Versiyon |
|---|---|---|
| Programlama dili | Python | 3.10+ |
| Sayısal hesap | NumPy | ≥1.24 |
| Görselleştirme | Matplotlib | ≥3.7 |
| Test framework | pytest | ≥7.0 |
| (Opsiyonel) JIT | Numba | ≥0.57 |
| Tip kontrolü | mypy | ≥1.0 |

**Bağımlılık listesi** (`requirements.txt`):
```
numpy>=1.24
matplotlib>=3.7
scipy>=1.10
pytest>=7.0
pyyaml>=6.0
```

### 1.4 Tasarım İlkeleri

1. **Modülerlik**: Her modül bağımsız test edilebilir
2. **Açık arayüzler**: Tip ipuçları + docstring zorunlu
3. **Tekrarlanabilirlik**: Tüm rastgelelik tohumla kontrol edilir
4. **Saf fonksiyonlar tercih**: Yan etki minimum, state explicit
5. **Tek sorumluluk**: Her dosya bir kavramı temsil eder

---

## 2. Mimari ve Veri Akışı

### 2.1 Modül Diyagramı

```
                   ┌──────────────────┐
                   │     main.py      │
                   │  (Orkestratör)   │
                   └────────┬─────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   ▼                   ▼
┌──────────────┐  ┌──────────────────┐  ┌─────────────┐
│ environment  │  │     robot        │  │  scenarios  │
│ (ground      │  │  (kinematik      │  │  (S1, S2,   │
│  truth)      │  │   model)         │  │   S3)       │
└──────┬───────┘  └────────┬─────────┘  └─────────────┘
       │                   │
       │                   │
       ▼                   ▼
┌──────────────────────────────────┐
│       sensors/ (gürültülü)       │
│  ┌────────┐ ┌─────┐ ┌─────────┐  │
│  │ lidar  │ │ imu │ │ encoder │  │
│  └────┬───┘ └──┬──┘ └────┬────┘  │
└───────┼────────┼─────────┼───────┘
        │        │         │
        │        ▼         ▼
        │   ┌────────────────────┐
        │   │  localization/     │
        │   │  ┌──────────────┐  │
        │   │  │dead_reckoning│  │
        │   │  ├──────────────┤  │
        │   │  │     EKF      │  │
        │   │  └──────┬───────┘  │
        │   └─────────┼──────────┘
        │             │ (x̂, ŷ, θ̂)
        ▼             ▼
┌──────────────────────────────────┐
│  mapping/ ◄─────  navigation/    │
│  occupancy   │   ┌─────────────┐ │
│  grid        │   │  APF / VFH+ │ │
│              │   └──────┬──────┘ │
└──────────────┘          │        │
                          ▼
                      (v, ω) ──► robot

         ┌────────────────────────┐
         │  analysis/ + viz/      │
         │  (post-run metrikler   │
         │   ve grafikler)        │
         └────────────────────────┘
```

### 2.2 Kritik Veri Akışı Kuralları

**⚠️ MİMARİ AÇISINDAN HAYATİ ÖNEM TAŞIYAN AYRIM:**

1. **Ground truth poz** (`robot_true.pose`) **SADECE şu modüller** kullanır:
   - `environment.py` (simülasyon ilerletme)
   - `sensors/*.py` (sensör ölçümlerini fizik olarak hesaplama)

2. **EKF tahmini poz** (`ekf.state`) **SADECE şu modüller** kullanır:
   - `navigation/*.py` (kuvvet/yön hesabı için robot konumu)
   - `mapping/occupancy_grid.py` (LiDAR ışınlarını haritaya yansıtmak için)
   - `visualization/*.py` (gösterim için)

3. **Dead reckoning poz** (`dr.state`) **SADECE şu modül** kullanır:
   - `analysis/metrics.py` (EKF ile karşılaştırma için)

**Bu ayrım ihlal edilirse**: SLAM'e doğru kayar (kapsam dışı), ya da kendine-referans çevrimi oluşur (yanıltıcı sonuçlar).

### 2.3 Zamanlama

- **Simülasyon döngüsü**: 10 Hz (Δt = 0.1 s)
- **Tüm sensörler aynı frekansta** örnekleniyor (asenkron kompleksiteden kaçınma)
- **Maksimum simülasyon süresi**: 60 s (başarısızlık eşiği)

---

## 3. Klasör/Dosya Yapısı

```
mobile_robots_project/
├── README.md                          # GitHub için ana doküman
├── PROJECT_SPEC.md                    # Bu doküman
├── requirements.txt
├── .gitignore
├── pytest.ini
│
├── src/
│   ├── __init__.py
│   ├── main.py                        # Orkestratör
│   ├── config.py                      # Tüm sabitler tek dosyada
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── robot.py                   # Non-holonomic kinematik
│   │   ├── environment.py             # Ground truth dünya
│   │   └── utils.py                   # wrap_angle, world_to_grid, vs.
│   │
│   ├── sensors/
│   │   ├── __init__.py
│   │   ├── lidar.py
│   │   ├── imu.py
│   │   └── encoder.py
│   │
│   ├── localization/
│   │   ├── __init__.py
│   │   ├── dead_reckoning.py
│   │   └── ekf.py
│   │
│   ├── mapping/
│   │   ├── __init__.py
│   │   └── occupancy_grid.py
│   │
│   ├── navigation/
│   │   ├── __init__.py
│   │   ├── apf.py
│   │   └── vfh.py
│   │
│   ├── scenarios/
│   │   ├── __init__.py
│   │   ├── definitions.py             # S1, S2, S3 tanımları
│   │   └── validation.py              # Senaryo doğrulama
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   └── metrics.py                 # RMSE, MAE, Monte Carlo
│   │
│   └── visualization/
│       ├── __init__.py
│       ├── live_animation.py          # Canlı animasyon
│       ├── plots.py                   # Post-run grafikleri
│       └── styles.py                  # Renk paleti, stil
│
├── tests/
│   ├── test_robot.py
│   ├── test_lidar.py
│   ├── test_ekf.py
│   ├── test_apf.py
│   ├── test_vfh.py
│   ├── test_occupancy_grid.py
│   └── test_scenarios.py
│
├── scripts/
│   ├── run_single.py                  # Tek koşturma
│   ├── run_monte_carlo.py             # 10 × 3 senaryo
│   ├── generate_figures.py            # Tüm rapor görselleri
│   └── noise_robustness_study.py      # Gürültü çarpan testi
│
├── results/                           # .gitignore'da (auto-üretilen)
│   ├── figures/
│   ├── data/
│   └── animations/
│
└── report/
    ├── report.tex                     # veya .md
    └── figures/                       # Rapora dahil edilecek görseller
```

---

## 4. Ortak Tanımlar ve Yardımcı Fonksiyonlar

### 4.1 Koordinat Sistemi

- **Dünya çerçevesi (W)**: Sol-alt köşe orijin, x sağa, y yukarı, θ x-ekseninden saat tersi yönde radyan.
- **Robot çerçevesi (R)**: Robot merkez, x ileri (robotun baktığı yön), y sol.
- **Grid indeksleri**: `(i, j)` — `i` x ekseni (sütun), `j` y ekseni (satır). NumPy konvansiyonu: `grid[j, i]`.

### 4.2 Birimler

| Büyüklük | Birim |
|---|---|
| Uzunluk | metre (m) |
| Açı | radyan (rad) |
| Hız | m/s |
| Açısal hız | rad/s |
| Zaman | saniye (s) |

### 4.3 Sabit Değerler (`src/config.py`)

```python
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
GOAL_TOLERANCE = 0.3        # [m]

# === LiDAR ===
LIDAR_N_RAYS = 180
LIDAR_ANGLE_RES = np.deg2rad(2.0)    # 2 derece
LIDAR_D_MIN = 0.1           # [m]
LIDAR_D_MAX = 5.0           # [m]
LIDAR_SIGMA_D = 0.02        # [m] Gauss gürültü standart sapması
LIDAR_P_OUTLIER = 0.02      # Aykırı değer olasılığı
LIDAR_RANGE_THRESHOLD = 0.95 # d_i > 0.95 * d_max ise "menzil dışı"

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
APF_F_REF = 5.0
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
```

### 4.4 Yardımcı Fonksiyonlar (`src/core/utils.py`)

```python
"""Tüm modüllerin paylaştığı temel yardımcılar."""
import numpy as np
from typing import Tuple


def wrap_angle(angle: float) -> float:
    """Açıyı [-π, π] aralığına sar.
    
    ⚠️ KRİTİK: EKF update'inde, navigasyon hata hesaplarında ve
    metrikler içinde HER YERDE kullanılmalı. Atlanırsa silent bug
    çıkar (örn. robot kendi etrafında deli gibi döner).
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


def world_to_grid(
    x: float, y: float, 
    origin: Tuple[float, float], 
    resolution: float
) -> Tuple[int, int]:
    """Dünya koordinatını grid indeksine çevir.
    
    Returns:
        (i, j) — i: x ekseni sütun indeksi, j: y ekseni satır indeksi
        NumPy erişimi: grid[j, i]
    """
    i = int(np.floor((x - origin[0]) / resolution))
    j = int(np.floor((y - origin[1]) / resolution))
    return i, j


def grid_to_world(
    i: int, j: int, 
    origin: Tuple[float, float], 
    resolution: float
) -> Tuple[float, float]:
    """Grid indeksini dünya koordinatına çevir (hücre merkezi)."""
    x = origin[0] + (i + 0.5) * resolution
    y = origin[1] + (j + 0.5) * resolution
    return x, y


def in_grid_bounds(i: int, j: int, grid_shape: Tuple[int, int]) -> bool:
    """Grid indeksleri sınırlar içinde mi kontrol et.
    
    Args:
        grid_shape: (height, width) — NumPy konvansiyonu (j_max, i_max)
    """
    return 0 <= i < grid_shape[1] and 0 <= j < grid_shape[0]


def bresenham(x0: int, y0: int, x1: int, y1: int) -> list[Tuple[int, int]]:
    """Bresenham çizgi algoritması — iki grid hücresi arasındaki yolu döndürür.
    
    Returns:
        Hücre indekslerinin listesi (başlangıç ve bitiş dahil).
    
    Notes:
        Tam sayı aritmetiği, çok hızlı.
        Numba @jit ile dekore edilebilir performans gerekirse.
    """
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    
    x, y = x0, y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    
    return points


def logodds_to_prob(l: np.ndarray) -> np.ndarray:
    """Log-odds → olasılık dönüşümü (vektorize)."""
    return 1.0 - 1.0 / (1.0 + np.exp(l))


def prob_to_logodds(p: np.ndarray) -> np.ndarray:
    """Olasılık → log-odds dönüşümü."""
    p = np.clip(p, 1e-9, 1.0 - 1e-9)  # log(0) önleme
    return np.log(p / (1.0 - p))
```

---

## 5. Robot Modeli (`robot.py`)

### 5.1 Teori Özeti

Diferansiyel sürüşlü (non-holonomic) robotun sürekli zamanlı kinematik denklemleri:

$$\dot{x} = v \cos\theta, \quad \dot{y} = v \sin\theta, \quad \dot{\theta} = \omega$$

**Midpoint integration** ile ayrık zamana geçiş (basit Euler'den daha doğru):

$$\bar{\theta}_t = \theta_{t-1} + \frac{\omega_t \Delta t}{2}$$
$$x_t = x_{t-1} + v_t \cos(\bar{\theta}_t) \Delta t$$
$$y_t = y_{t-1} + v_t \sin(\bar{\theta}_t) \Delta t$$
$$\theta_t = \theta_{t-1} + \omega_t \Delta t$$

### 5.2 ⚠️ Dikkat Edilecek Noktalar

1. **Midpoint integration kullan, basit Euler kullanma.** Robot dönerken hata birikimini ciddi azaltır.
2. **θ'yı her güncelleme sonrası wrap_angle ile sar.** Yoksa zamanla θ → ∞ olur, trig hesapları doğru çalışır ama görselleştirme bozulur.
3. **v, ω input olarak alınır — bunlar `Robot.step()` fonksiyonuna verilen kontrol komutlarıdır.** Robot'un içinde "ben şimdi hızlanayım" gibi bir mantık YOK.
4. **Ground truth robot** ile **estimated robot** AYNI sınıfı kullanır; sadece farklı pozları temsil eder.

### 5.3 Arayüz

```python
# src/core/robot.py

from dataclasses import dataclass
import numpy as np
from src.core.utils import wrap_angle
from src.config import DT


@dataclass
class RobotState:
    """Robot durumu: (x, y, θ).
    
    Attributes:
        x: Dünya koordinatı x [m]
        y: Dünya koordinatı y [m]
        theta: Yönelim [rad], [-π, π] aralığında
    """
    x: float
    y: float
    theta: float
    
    def as_array(self) -> np.ndarray:
        """Durumu 3 elemanlı NumPy dizisi olarak döndür."""
        return np.array([self.x, self.y, self.theta])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'RobotState':
        """3 elemanlı diziden durum oluştur."""
        return cls(x=float(arr[0]), y=float(arr[1]), theta=float(arr[2]))


class Robot:
    """Non-holonomic (diferansiyel) mobil robot kinematik modeli.
    
    Hem ground truth simülasyon hem de localization için aynı sınıf kullanılır.
    """
    
    def __init__(self, initial_state: RobotState):
        self.state = initial_state
    
    def step(self, v: float, omega: float, dt: float = DT) -> RobotState:
        """Robot durumunu midpoint integration ile ilerlet.
        
        Args:
            v: Doğrusal hız [m/s]
            omega: Açısal hız [rad/s]
            dt: Zaman adımı [s]
        
        Returns:
            Yeni durum (aynı zamanda self.state güncellenir).
        
        Implementation:
            theta_mid = theta + omega * dt / 2
            x_new = x + v * cos(theta_mid) * dt
            y_new = y + v * sin(theta_mid) * dt
            theta_new = wrap(theta + omega * dt)
        """
        # TODO: Claude Code burayı implement edecek
        pass
    
    @staticmethod
    def predict(state: RobotState, v: float, omega: float, dt: float = DT) -> RobotState:
        """Saf fonksiyon: durumu değiştirmeden bir sonraki durumu tahmin et.
        
        EKF predict adımında kullanılır.
        """
        # TODO: Implementation
        pass
```

### 5.4 Test Gereksinimleri (`tests/test_robot.py`)

```python
# Test 1: Düz çizgi hareketi
# v=1.0, omega=0, dt=1.0 → (x, y, θ) = (1.0, 0.0, 0.0) (θ_0=0'dan başlanarak)

# Test 2: Yerinde dönme
# v=0, omega=π/2, dt=1.0 → (x, y, θ) = (0, 0, π/2)

# Test 3: Daire hareketi
# v=1.0, omega=1.0, dt=1.0, başlangıç (0,0,0)
# Beklenen: θ_new = 1.0 rad, x_new ≈ cos(0.5), y_new ≈ sin(0.5)
# (Midpoint sayesinde basit Euler'den farklı sonuç)

# Test 4: Açı sarması
# θ_0 = 3.0, omega = 1.0, dt=1.0 → θ_new = wrap(4.0) ≈ -2.28 (NOT 4.0)
```

---

## 6. Sensör Modülleri (`sensors/`)

### 6.1 LiDAR (`sensors/lidar.py`)

#### 6.1.1 Teori Özeti

2B LiDAR'ı **N = 180 ışın** ile simüle ediyoruz, açısal çözünürlük 2°. Her ışın için:
1. Robotun **ground truth pozundan** ışın gönder
2. Tüm engellerle kesişim hesapla, en yakın olanı seç (yoksa d_max)
3. Gauss gürültüsü ekle
4. Outlier olabilir (P = 0.02)
5. Min/max menzile clip et

#### 6.1.2 ⚠️ Dikkat Edilecek Noktalar

1. **Ground truth poz kullan!** EKF poz değil. LiDAR fiziksel ölçüm yapar, robotun gerçekten nerede olduğuna bakar.
2. **Açı sistematiği**: `α_i = i * Δα - π` → ışın açıları [-π, π], yani robot etrafındaki tüm yönler.
3. **Işın açısı dünya çerçevesinde**: `φ_i = robot.theta + α_i` (kesişim hesabı dünya çerçevesinde yapılıyor).
4. **Outlier** ölçümleri tamamen rastgele — gerçek mesafeden bağımsız.
5. **Negatif/sıfır mesafe imkansız**: clip ile [d_min, d_max] aralığına zorla.
6. **Hayalet engel önleme**: d_i > 0.95*d_max ise "menzil dışı", grid'de bu son hücre engel olarak işaretlenmemeli (occupancy grid modülünün sorumluluğu, ama LiDAR çıktısında bir bayrak iletmek faydalı).

#### 6.1.3 Işın-Engel Kesişim Algoritmaları

**Daire ile kesişim:**

```python
def intersect_ray_circle(
    ox: float, oy: float,      # Işın başlangıcı
    phi: float,                # Işın açısı (dünya çerçevesi)
    cx: float, cy: float,      # Daire merkezi
    r: float                   # Daire yarıçapı
) -> Optional[float]:
    """Işın-daire en yakın kesişim mesafesini döndür. Yoksa None.
    
    Quadratic equation:
        a*t² + b*t + c = 0
        a = 1
        b = -2 * (cos(φ)*(cx - ox) + sin(φ)*(cy - oy))
        c = (cx - ox)² + (cy - oy)² - r²
    """
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    dx = cx - ox
    dy = cy - oy
    
    a = 1.0
    b = -2.0 * (cos_phi * dx + sin_phi * dy)
    c = dx * dx + dy * dy - r * r
    
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    
    sqrt_disc = np.sqrt(disc)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)
    
    # En küçük pozitif kök
    if t1 > 0:
        return t1
    elif t2 > 0:
        return t2
    return None
```

**Çizgi segmenti ile kesişim:**

```python
def intersect_ray_segment(
    ox: float, oy: float,
    phi: float,
    ax: float, ay: float,      # Segment başlangıç
    bx: float, by: float       # Segment bitiş
) -> Optional[float]:
    """Işın-segment kesişim mesafesi.
    
    Linear system (Cramer):
        [cos(φ)  -(bx-ax)] [t]   [ax - ox]
        [sin(φ)  -(by-ay)] [s] = [ay - oy]
        
        Geçerli kesişim: t > 0 AND 0 ≤ s ≤ 1
    """
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    
    dx_seg = bx - ax
    dy_seg = by - ay
    
    det = cos_phi * (-dy_seg) - sin_phi * (-dx_seg)
    if abs(det) < 1e-9:
        return None  # Paralel
    
    rhs_x = ax - ox
    rhs_y = ay - oy
    
    t = (rhs_x * (-dy_seg) - rhs_y * (-dx_seg)) / det
    s = (cos_phi * rhs_y - sin_phi * rhs_x) / det
    
    if t > 0 and 0 <= s <= 1:
        return t
    return None


def intersect_ray_rectangle(
    ox: float, oy: float,
    phi: float,
    cx: float, cy: float,      # Dikdörtgen merkezi
    w: float, h: float          # Genişlik (x), yükseklik (y)
) -> Optional[float]:
    """Dikdörtgeni 4 segmente böl, en yakın kesişimi döndür."""
    half_w = w / 2
    half_h = h / 2
    
    # 4 köşe
    p1 = (cx - half_w, cy - half_h)
    p2 = (cx + half_w, cy - half_h)
    p3 = (cx + half_w, cy + half_h)
    p4 = (cx - half_w, cy + half_h)
    
    # 4 kenar
    segments = [(p1, p2), (p2, p3), (p3, p4), (p4, p1)]
    
    min_t = None
    for (a, b) in segments:
        t = intersect_ray_segment(ox, oy, phi, a[0], a[1], b[0], b[1])
        if t is not None and (min_t is None or t < min_t):
            min_t = t
    
    return min_t
```

#### 6.1.4 Arayüz

```python
# src/sensors/lidar.py

from dataclasses import dataclass
import numpy as np
from typing import List, Optional
from src.core.robot import RobotState
from src.config import (
    LIDAR_N_RAYS, LIDAR_ANGLE_RES, LIDAR_D_MIN, LIDAR_D_MAX,
    LIDAR_SIGMA_D, LIDAR_P_OUTLIER, LIDAR_RANGE_THRESHOLD
)


@dataclass
class LidarScan:
    """Tek bir LiDAR taramasını temsil eder.
    
    Attributes:
        angles: Işın açıları [rad], robot çerçevesinde, [-π, π]
        ranges: Mesafe ölçümleri [m]
        is_max_range: Bayrak: True ise ışın menzile takılı (engel yok)
    """
    angles: np.ndarray         # Shape: (N,)
    ranges: np.ndarray         # Shape: (N,)
    is_max_range: np.ndarray   # Shape: (N,), bool


class Lidar:
    """2B LiDAR sensör simülatörü.
    
    Ground truth robot pozunu ve engel listesini alır, gürültülü mesafe
    ölçümleri üretir.
    """
    
    def __init__(self, rng: np.random.Generator):
        """
        Args:
            rng: NumPy random generator. Tekrarlanabilirlik için.
        """
        self.rng = rng
        # Önceden hesaplanmış ışın açıları (robot çerçevesinde)
        self.angles = np.array([
            i * LIDAR_ANGLE_RES - np.pi 
            for i in range(LIDAR_N_RAYS)
        ])
    
    def scan(
        self, 
        robot_pose: RobotState, 
        obstacles: List['Obstacle']
    ) -> LidarScan:
        """Bir tarama gerçekleştir.
        
        ⚠️ robot_pose MUTLAKA ground truth olmalı!
        """
        ranges = np.zeros(LIDAR_N_RAYS)
        is_max = np.zeros(LIDAR_N_RAYS, dtype=bool)
        
        for i, alpha in enumerate(self.angles):
            phi = robot_pose.theta + alpha
            
            # Tüm engellerle kesişim, en yakın olanı bul
            d_true = LIDAR_D_MAX
            for obs in obstacles:
                t = obs.ray_intersect(robot_pose.x, robot_pose.y, phi)
                if t is not None and 0 < t < d_true:
                    d_true = t
            
            # Outlier?
            if self.rng.random() < LIDAR_P_OUTLIER:
                d_meas = self.rng.uniform(LIDAR_D_MIN, LIDAR_D_MAX)
            else:
                # Gauss gürültü
                d_meas = d_true + self.rng.normal(0, LIDAR_SIGMA_D)
            
            # Clip
            d_meas = np.clip(d_meas, LIDAR_D_MIN, LIDAR_D_MAX)
            
            ranges[i] = d_meas
            is_max[i] = d_meas > LIDAR_RANGE_THRESHOLD * LIDAR_D_MAX
        
        return LidarScan(
            angles=self.angles.copy(),
            ranges=ranges,
            is_max_range=is_max
        )
    
    @staticmethod
    def filter(scan: LidarScan) -> LidarScan:
        """Ham veriyi filtrele: menzil + medyan.
        
        ⚠️ Bu fonksiyon SAF — orijinal scan'i değiştirmez.
        """
        # 1. Menzil filtresi: çok yakın/çok uzak invalid
        valid = (scan.ranges > LIDAR_D_MIN) & \
                (scan.ranges < LIDAR_RANGE_THRESHOLD * LIDAR_D_MAX)
        
        # 2. Medyan filtresi: 3-pencere
        ranges_filtered = scan.ranges.copy()
        n = len(scan.ranges)
        for i in range(n):
            if valid[i]:
                window = [
                    scan.ranges[(i - 1) % n],
                    scan.ranges[i],
                    scan.ranges[(i + 1) % n]
                ]
                ranges_filtered[i] = np.median(window)
        
        return LidarScan(
            angles=scan.angles.copy(),
            ranges=ranges_filtered,
            is_max_range=scan.is_max_range.copy()
        )
```

### 6.2 IMU (`sensors/imu.py`)

#### 6.2.1 Teori

IMU'yu **yönelim ölçer** olarak modelliyoruz (gerçekte gyro + accelerometer + magnetometer füzyonu ile yönelim elde edilir; biz sonucu doğrudan simüle ediyoruz):

$$z_{IMU} = \theta_{true} + \nu, \quad \nu \sim \mathcal{N}(0, \sigma_{IMU}^2)$$

#### 6.2.2 ⚠️ Dikkat

1. **Açı sarması**: Ölçüm her zaman [-π, π] aralığında olmalı.
2. **Bias modellemiyoruz** — basit tutuyoruz. Gerçek IMU'da yavaş kayan bir bias olur, ama bu seviyede simülasyon yeterli.

#### 6.2.3 Arayüz

```python
# src/sensors/imu.py

import numpy as np
from src.core.robot import RobotState
from src.core.utils import wrap_angle
from src.config import IMU_SIGMA_THETA


class IMU:
    """IMU sensör simülatörü — yönelim (θ) ölçer."""
    
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
    
    def measure(self, robot_pose: RobotState) -> float:
        """Yönelim ölçümü döndür.
        
        Args:
            robot_pose: Ground truth robot pozu
        
        Returns:
            Gürültülü θ ölçümü, [-π, π] aralığında.
        """
        z = robot_pose.theta + self.rng.normal(0, IMU_SIGMA_THETA)
        return wrap_angle(z)
```

### 6.3 Encoder (`sensors/encoder.py`)

#### 6.3.1 Teori

Tekerlek encoder'ı **gürültülü (v, ω) ölçümü** verir. Gerçekte sol/sağ tekerlek hızlarından türetilir; biz doğrudan (v, ω) simüle ediyoruz.

$$v_{enc} = v_{true} + \nu_v, \quad \nu_v \sim \mathcal{N}(0, \sigma_v^2)$$
$$\omega_{enc} = \omega_{true} + \nu_\omega, \quad \nu_\omega \sim \mathcal{N}(0, \sigma_\omega^2)$$

#### 6.3.2 ⚠️ Dikkat

- Encoder, robotun **uyguladığı kontrol komutunu** ölçüyor (yani v_true = sent_v + gürültü gibi düşünebilirsin). Mimaride: kontrol komutu robot'a verilir, encoder o komutu (gürültülü olarak) "geri okur".
- Pratikte: `Encoder.measure(v_cmd, omega_cmd)` — komut + gürültü.

#### 6.3.3 Arayüz

```python
# src/sensors/encoder.py

import numpy as np
from typing import Tuple
from src.config import ENCODER_SIGMA_V, ENCODER_SIGMA_OMEGA


class Encoder:
    """Tekerlek encoder simülatörü — (v, ω) ölçer."""
    
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
    
    def measure(self, v_true: float, omega_true: float) -> Tuple[float, float]:
        """Doğrusal ve açısal hız ölçümü.
        
        Args:
            v_true: Gerçek doğrusal hız (robotun uyguladığı komut)
            omega_true: Gerçek açısal hız
        
        Returns:
            (v_measured, omega_measured)
        """
        v_meas = v_true + self.rng.normal(0, ENCODER_SIGMA_V)
        omega_meas = omega_true + self.rng.normal(0, ENCODER_SIGMA_OMEGA)
        return v_meas, omega_meas
```

---

## 7. Lokalizasyon (`localization/`)

### 7.1 Dead Reckoning (`localization/dead_reckoning.py`)

#### 7.1.1 Teori

Encoder ölçümlerini doğrudan integrate et — hata düzeltmesi YOK. **Baseline** olarak EKF ile karşılaştırma için.

#### 7.1.2 Arayüz

```python
# src/localization/dead_reckoning.py

from src.core.robot import Robot, RobotState
from src.config import DT


class DeadReckoning:
    """Sadece encoder ile pozisyon takibi. Hata düzeltmesi YOK."""
    
    def __init__(self, initial_state: RobotState):
        self.state = initial_state
    
    def update(self, v_enc: float, omega_enc: float) -> RobotState:
        """Encoder ölçümlerini integrate et.
        
        Args:
            v_enc: Encoder'dan okunan doğrusal hız
            omega_enc: Encoder'dan okunan açısal hız
        
        Returns:
            Güncellenmiş tahmini durum.
        """
        self.state = Robot.predict(self.state, v_enc, omega_enc, DT)
        return self.state
```

### 7.2 EKF (`localization/ekf.py`)

#### 7.2.1 Teori (Tam Özet)

**Durum**: $\mathbf{x} = [x, y, \theta]^T \in \mathbb{R}^3$

**Kontrol girdisi** (encoder ölçümü): $\mathbf{u} = [v, \omega]^T$

**Gözlem** (IMU ölçümü): $z = \theta + \nu$

**Hareket modeli Jacobian'ları** (Blok 1'den):

$$\bar{\theta} = \theta_{t-1} + \frac{\omega_t \Delta t}{2}$$

$$F_t = \begin{bmatrix} 1 & 0 & -v_t \sin(\bar{\theta}) \Delta t \\ 0 & 1 & v_t \cos(\bar{\theta}) \Delta t \\ 0 & 0 & 1 \end{bmatrix}$$

$$V_t = \begin{bmatrix} \cos(\bar{\theta})\Delta t & -\frac{v_t \sin(\bar{\theta})\Delta t^2}{2} \\ \sin(\bar{\theta})\Delta t & \frac{v_t \cos(\bar{\theta})\Delta t^2}{2} \\ 0 & \Delta t \end{bmatrix}$$

**Proses gürültüsü**:

$$M = \begin{bmatrix} \sigma_v^2 & 0 \\ 0 & \sigma_\omega^2 \end{bmatrix}, \quad Q_t = V_t M V_t^T$$

**Gözlem modeli**:

$$h(\mathbf{x}) = \theta, \quad H = [0, 0, 1], \quad R = \sigma_{IMU}^2$$

**Predict**:
$$\hat{\mathbf{x}}_{t|t-1} = f(\hat{\mathbf{x}}_{t-1}, \mathbf{u}_t)$$
$$P_{t|t-1} = F_t P_{t-1} F_t^T + Q_t$$

**Update**:
$$y_t = \text{wrap}(z_t - \hat{\theta}_{t|t-1})$$
$$S_t = H P_{t|t-1} H^T + R = P_{33} + R$$
$$K_t = P_{t|t-1} H^T / S_t$$
$$\hat{\mathbf{x}}_t = \hat{\mathbf{x}}_{t|t-1} + K_t y_t$$
$$\hat{\theta}_t = \text{wrap}(\hat{\theta}_t)$$
$$P_t = (I - K_t H) P_{t|t-1}$$

#### 7.2.2 ⚠️ Kritik Dikkat Noktaları

1. **Açı sarması iki yerde**: (a) inovasyon hesabında (`y = wrap(z - h)`), (b) state güncellemesinden sonra (`x[2] = wrap(x[2])`). İkisi de YAPILMALI.

2. **Q hesabı her adımda yenilenir**: V_t'yi kullanır, V_t güncel v ve θ'ya bağlıdır. Sabit Q kullanma!

3. **Kovaryans pozitif tanımlılık**: Sayısal hatalar zamanla P'yi simetrik olmaktan çıkarabilir. Her update sonrası **simetrize et**:
   ```python
   P = 0.5 * (P + P.T)
   ```
   Joseph form kullanmak alternatif daha sağlam yöntem, ama bu projede simetrize yeterli.

4. **Float64 kullan, float32 değil**. Sayısal hassasiyet kritik.

5. **İlk durum belirsizliği**: P_0 = diag(0.01, 0.01, 0.01) — robot başlangıçta nerede olduğunu biliyor. Çok büyük başlatma EKF'i karıştırır.

6. **Test edilebilirlik**: predict() ve update() ayrı public metotlar olsun, debug için. step() içinde sırayla çağrılır.

#### 7.2.3 Arayüz

```python
# src/localization/ekf.py

import numpy as np
from src.core.robot import Robot, RobotState
from src.core.utils import wrap_angle
from src.config import (
    DT, EKF_P0,
    ENCODER_SIGMA_V, ENCODER_SIGMA_OMEGA,
    IMU_SIGMA_THETA
)


class EKF:
    """Genişletilmiş Kalman Filtresi: Encoder + IMU füzyonu.
    
    Durum: [x, y, θ]
    Kontrol: [v_enc, ω_enc]
    Gözlem: θ_IMU
    """
    
    def __init__(self, initial_state: RobotState):
        self.x = initial_state.as_array()           # Shape: (3,)
        self.P = EKF_P0.copy()                       # Shape: (3, 3)
        
        # Sabit matrisler
        self.M = np.diag([ENCODER_SIGMA_V**2, ENCODER_SIGMA_OMEGA**2])
        self.R = IMU_SIGMA_THETA**2                  # Skalar
        self.H = np.array([[0.0, 0.0, 1.0]])         # Shape: (1, 3)
    
    def predict(self, v: float, omega: float, dt: float = DT) -> None:
        """EKF predict adımı.
        
        Args:
            v: Encoder doğrusal hız ölçümü
            omega: Encoder açısal hız ölçümü
        """
        x, y, theta = self.x
        theta_mid = theta + omega * dt / 2
        cos_m = np.cos(theta_mid)
        sin_m = np.sin(theta_mid)
        
        # Durum tahmini (midpoint integration)
        self.x[0] = x + v * cos_m * dt
        self.x[1] = y + v * sin_m * dt
        self.x[2] = wrap_angle(theta + omega * dt)
        
        # Jacobian F (3x3)
        F = np.array([
            [1, 0, -v * sin_m * dt],
            [0, 1,  v * cos_m * dt],
            [0, 0,  1.0           ]
        ])
        
        # Jacobian V (3x2)
        V = np.array([
            [cos_m * dt, -v * sin_m * dt**2 / 2],
            [sin_m * dt,  v * cos_m * dt**2 / 2],
            [0.0,         dt                     ]
        ])
        
        # Proses gürültüsü
        Q = V @ self.M @ V.T
        
        # Kovaryans tahmini
        self.P = F @ self.P @ F.T + Q
        
        # Simetri koru
        self.P = 0.5 * (self.P + self.P.T)
    
    def update(self, z_theta: float) -> None:
        """EKF update adımı (IMU yönelim ölçümü).
        
        Args:
            z_theta: IMU'dan gelen yönelim ölçümü [rad]
        """
        # İnovasyon (açı sarması!)
        innovation = wrap_angle(z_theta - self.x[2])
        
        # İnovasyon kovaryansı (skalar)
        S = self.P[2, 2] + self.R
        
        # Kalman kazancı (3x1)
        K = self.P[:, 2:3] / S         # Shape: (3, 1)
        
        # Durum güncellemesi
        self.x = self.x + (K.flatten() * innovation)
        self.x[2] = wrap_angle(self.x[2])
        
        # Kovaryans güncellemesi
        I = np.eye(3)
        self.P = (I - K @ self.H) @ self.P
        
        # Simetri koru
        self.P = 0.5 * (self.P + self.P.T)
    
    def step(self, v_enc: float, omega_enc: float, z_imu: float) -> RobotState:
        """Bir tam EKF adımı (predict + update).
        
        Returns:
            Güncel durum tahmini.
        """
        self.predict(v_enc, omega_enc)
        self.update(z_imu)
        return RobotState.from_array(self.x)
    
    def get_state(self) -> RobotState:
        return RobotState.from_array(self.x)
    
    def get_covariance(self) -> np.ndarray:
        return self.P.copy()
```

#### 7.2.4 Test Gereksinimleri

```python
# tests/test_ekf.py

# Test 1: Ölçüm yokken (sadece predict), durum dead reckoning ile aynı olmalı.

# Test 2: Mükemmel IMU (R çok küçük) verildiğinde, θ tahmini ölçüme yapışmalı.

# Test 3: Belirli bir senaryo için: 
#   start = (0, 0, 0)
#   100 adım boyunca v=0.5, omega=0 (düz çizgi)
#   gürültü sabit tohumla
#   x_true(t=10s) = 5.0
#   x_EKF(t=10s) beklenen aralık: 4.9 - 5.1
#   x_DR(t=10s) beklenen aralık: 4.7 - 5.3 (daha geniş varyans)

# Test 4: Kovaryans matrisi her zaman pozitif tanımlı olmalı.
#   Her adımdan sonra eigvalsh(P) > 0 kontrolü.

# Test 5: Açı sarması.
#   Robot yavaş yavaş θ = π'yi aşarsa, EKF de aynı şekilde sarmalı.
#   θ asla |θ| > π yapmamalı.
```

---

## 8. Haritalama (`mapping/occupancy_grid.py`)

### 8.1 Teori Özeti

20×20 m alan, 0.1 m hücre → 200×200 = 40000 hücre. Log-odds gösterimi:

$$l(c_i | z_{1:t}) = l(c_i | z_{1:t-1}) + l_{ISM}(c_i, z_t)$$

Ters sensör modeli: Işın boyunca hücreler boş (l_free), son hücre engel (l_occ — eğer ışın menzile takılı değilse), ötesi dokunma.

### 8.2 ⚠️ Dikkat Edilecek Noktalar

1. **EKF tahmini poz kullan**, ground truth değil. Bu kasıtlı bir tasarım kararı — raporda EKF kalitesinin haritaya yansımasını göstermek için kıymetli.

2. **Hayalet engel önleme**: `scan.is_max_range[i] == True` ise son hücreyi engel olarak işaretleme, sadece ışın boyunca boş işaretle.

3. **Doyma sınırları**: Her güncelleme sonrası `np.clip(grid, L_MIN, L_MAX)` — yoksa dinamik ortamda değişiklik gözükmez.

4. **Sınır kontrolü**: Işın grid dışına çıkabilir (özellikle robot kenara yakınsa). Bresenham çıktısını filtreleme zorunlu.

5. **NumPy konvansiyonu**: `grid[j, i]` — `j` satır (y), `i` sütun (x). Karıştırılırsa harita transpoze olur.

6. **Performance**: Saf Python Bresenham 180 ışın × 10 Hz'de yavaş olabilir. İlk önce çalıştır, ölç. Gerekirse:
   - Bresenham'ı numba @jit ile dekore et
   - Veya ray-cast batch'ini vektorize et

### 8.3 Arayüz

```python
# src/mapping/occupancy_grid.py

import numpy as np
from typing import Tuple
from src.core.robot import RobotState
from src.core.utils import bresenham, world_to_grid, in_grid_bounds, logodds_to_prob
from src.sensors.lidar import LidarScan
from src.config import (
    GRID_RESOLUTION, WORLD_SIZE,
    L_OCC, L_FREE, L_0, L_MIN, L_MAX
)


class OccupancyGrid:
    """Log-odds tabanlı 2B meşguliyet ızgarası.
    
    Sadece görselleştirme ve harita çıktısı için kullanılır.
    Lokalizasyon veya navigasyon için KULLANILMAZ.
    """
    
    def __init__(self, world_size: Tuple[float, float] = WORLD_SIZE):
        self.resolution = GRID_RESOLUTION
        self.origin = (0.0, 0.0)
        
        # Grid boyutları
        self.width = int(world_size[0] / self.resolution)   # i ekseni (x)
        self.height = int(world_size[1] / self.resolution)  # j ekseni (y)
        
        # Log-odds dizisi, başlangıçta tümü 0 (P = 0.5)
        self.grid = np.full((self.height, self.width), L_0, dtype=np.float64)
    
    def update(self, robot_pose: RobotState, scan: LidarScan) -> None:
        """LiDAR taramasını haritaya entegre et.
        
        ⚠️ robot_pose EKF tahmini olmalı.
        """
        rx, ry, rtheta = robot_pose.x, robot_pose.y, robot_pose.theta
        i_r, j_r = world_to_grid(rx, ry, self.origin, self.resolution)
        
        for alpha, d, is_max in zip(scan.angles, scan.ranges, scan.is_max_range):
            phi = rtheta + alpha
            ex = rx + d * np.cos(phi)
            ey = ry + d * np.sin(phi)
            i_e, j_e = world_to_grid(ex, ey, self.origin, self.resolution)
            
            # Bresenham ile ışın hücrelerini bul
            cells = bresenham(i_r, j_r, i_e, j_e)
            
            # Sınır içi hücreleri filtrele
            cells_valid = [
                (i, j) for (i, j) in cells 
                if in_grid_bounds(i, j, self.grid.shape)
            ]
            
            if not cells_valid:
                continue
            
            if is_max:
                # Menzile takılı: tüm hücreler (son dahil) boş
                for (i, j) in cells_valid:
                    self.grid[j, i] += L_FREE
            else:
                # Engel gözlemi: son hariç boş, son engel
                for (i, j) in cells_valid[:-1]:
                    self.grid[j, i] += L_FREE
                
                # Son hücre engel
                i_last, j_last = cells_valid[-1]
                self.grid[j_last, i_last] += L_OCC
        
        # Doyma sınırları
        np.clip(self.grid, L_MIN, L_MAX, out=self.grid)
    
    def get_probability_map(self) -> np.ndarray:
        """Log-odds → olasılık dönüşümü, görselleştirme için."""
        return logodds_to_prob(self.grid)
    
    def get_explored_ratio(self) -> float:
        """Keşfedilen hücrelerin oranı (P ≠ 0.5 olanlar)."""
        prob = self.get_probability_map()
        explored = (np.abs(prob - 0.5) > 0.1).sum()
        return explored / self.grid.size
```

---

## 9. Navigasyon (`navigation/`)

### 9.1 APF (`navigation/apf.py`)

#### 9.1.1 Teori (Hızlı Özet)

**Çekici kuvvet** (hibrit: parabolik yakın, konik uzak):
- $d \leq d^*_{goal}$: $\mathbf{F}_{att} = k_{att}(\mathbf{q}_{goal} - \mathbf{q})$
- $d > d^*_{goal}$: $\mathbf{F}_{att} = k_{att} \cdot d^*_{goal} \cdot \frac{\mathbf{q}_{goal} - \mathbf{q}}{d_{goal}}$

**İtici kuvvet** (LiDAR ışını başına):
- $d_i \leq d_0$: $\mathbf{F}_{rep,i} = k_{rep} \left(\frac{1}{d_i} - \frac{1}{d_0}\right) \frac{1}{d_i^2} \cdot (-\hat{\mathbf{n}}_i)$
- $d_i > d_0$: 0

Burada $\hat{\mathbf{n}}_i = [\cos(\theta + \alpha_i), \sin(\theta + \alpha_i)]$ — robottan ışın hedefine doğru birim vektör.

**Non-holonomic dönüşüm**:
- $\phi_F = \text{atan2}(F_y, F_x)$
- $\Delta\phi = \text{wrap}(\phi_F - \theta)$
- $\omega = k_\omega \cdot \Delta\phi$
- $v = v_{max} \cdot \cos(\Delta\phi) \cdot \min(\|F\|/F_{ref}, 1)$ if $|\Delta\phi| < \pi/2$ else 0

#### 9.1.2 ⚠️ Dikkat Edilecek Noktalar

1. **EKF pozu kullan**, ground truth değil.
2. **İtici kuvvet vektörü engelden uzağa doğru** olmalı. Işın yönü engele doğru, o yüzden başında eksi işaret.
3. **Yerel minimum tespiti**: hız küçük + kuvvet küçük + hedef uzak. 10 adım üst üste böyleyse müdahale et.
4. **Random kick veya tanjant kaçış**: ilk müdahale random, başarısız olursa tanjant.
5. **Saturasyon her zaman uygulanır**: v ∈ [0, V_MAX], ω ∈ [-OMEGA_MAX, +OMEGA_MAX].
6. **Hedef varış kontrolü**: `d_goal < GOAL_TOLERANCE` → (0, 0) komutu döndür.
7. **Filtrelenmiş LiDAR kullan**, ham veriyi değil.

#### 9.1.3 Arayüz

```python
# src/navigation/apf.py

import numpy as np
from typing import Tuple
from src.core.robot import RobotState
from src.core.utils import wrap_angle
from src.sensors.lidar import LidarScan
from src.config import (
    APF_K_ATT, APF_K_REP, APF_D_0, APF_D_GOAL_STAR,
    APF_K_OMEGA, APF_F_REF,
    V_MAX, OMEGA_MAX, GOAL_TOLERANCE,
    APF_STUCK_THRESHOLD, APF_F_MIN, APF_F_KICK
)


class APFNavigator:
    """Artificial Potential Field tabanlı reaktif navigatör.
    
    Yerel minimum kaçışı için iki katmanlı strateji:
        1. Random perturbation (ilk)
        2. Tanjant kaçış (random başarısızsa)
    """
    
    def __init__(self, goal: Tuple[float, float], rng: np.random.Generator):
        self.goal = np.array(goal)
        self.rng = rng
        self.stuck_counter = 0
        self.escape_mode = 'none'   # 'none' | 'random' | 'tangent'
    
    def compute_attractive(self, pos: np.ndarray) -> np.ndarray:
        """Hibrit çekici kuvvet (parabolik + konik).
        
        Args:
            pos: Robotun (x, y) konumu, shape (2,)
        
        Returns:
            Kuvvet vektörü, shape (2,)
        """
        diff = self.goal - pos
        d = np.linalg.norm(diff)
        if d < 1e-9:
            return np.zeros(2)
        
        if d <= APF_D_GOAL_STAR:
            # Parabolik bölge
            return APF_K_ATT * diff
        else:
            # Konik bölge
            return APF_K_ATT * APF_D_GOAL_STAR * diff / d
    
    def compute_repulsive(
        self, 
        robot_pose: RobotState, 
        scan: LidarScan
    ) -> np.ndarray:
        """LiDAR ışınlarından itici kuvvet topla.
        
        Returns:
            Toplam itici kuvvet vektörü (dünya çerçevesi), shape (2,)
        """
        F = np.zeros(2)
        for alpha, d, is_max in zip(scan.angles, scan.ranges, scan.is_max_range):
            if d > APF_D_0 or is_max:
                continue
            
            # Engelden robota doğru birim vektör (eksi: robotun ışın yönünün tersi)
            phi = robot_pose.theta + alpha
            n_hat = np.array([-np.cos(phi), -np.sin(phi)])
            
            # Khatib formülü
            magnitude = APF_K_REP * (1.0 / d - 1.0 / APF_D_0) / (d * d)
            F += magnitude * n_hat
        
        return F
    
    def detect_local_minimum(self, F_net: np.ndarray, d_goal: float) -> bool:
        """Yerel minimum tespiti."""
        return (np.linalg.norm(F_net) < APF_F_MIN and 
                d_goal > GOAL_TOLERANCE)
    
    def apply_escape(self, F_net: np.ndarray, scan: LidarScan, robot_pose: RobotState) -> np.ndarray:
        """Yerel minimum kaçış stratejisi.
        
        İlk müdahale random, başarısızlık devam ederse tanjant.
        """
        if self.escape_mode == 'random' or self.stuck_counter < 2 * APF_STUCK_THRESHOLD:
            # Random perturbation
            angle = self.rng.uniform(-np.pi, np.pi)
            F_kick = APF_F_KICK * np.array([np.cos(angle), np.sin(angle)])
            self.escape_mode = 'random'
            return F_net + F_kick
        else:
            # Tanjant kaçış: en yakın engelin yüzeyi boyunca
            min_idx = np.argmin(scan.ranges)
            phi = robot_pose.theta + scan.angles[min_idx]
            n_hat = np.array([-np.cos(phi), -np.sin(phi)])  # Engelden robota
            t_hat = np.array([-n_hat[1], n_hat[0]])         # 90° dönmüş
            
            # Hangi yön hedefe daha yakın?
            goal_dir = self.goal - np.array([robot_pose.x, robot_pose.y])
            goal_dir = goal_dir / (np.linalg.norm(goal_dir) + 1e-9)
            
            if np.dot(t_hat, goal_dir) < 0:
                t_hat = -t_hat
            
            self.escape_mode = 'tangent'
            return F_net + APF_F_KICK * t_hat
    
    def compute_command(
        self, 
        robot_pose: RobotState, 
        scan: LidarScan
    ) -> Tuple[float, float]:
        """(v, ω) kontrol komutu hesapla.
        
        Args:
            robot_pose: EKF tahmini poz
            scan: Filtrelenmiş LiDAR taraması
        
        Returns:
            (v, omega) — saturasyon uygulanmış kontrol komutları
        """
        pos = np.array([robot_pose.x, robot_pose.y])
        d_goal = np.linalg.norm(self.goal - pos)
        
        # Hedefe vardı mı?
        if d_goal < GOAL_TOLERANCE:
            return 0.0, 0.0
        
        # Kuvvetleri hesapla
        F_att = self.compute_attractive(pos)
        F_rep = self.compute_repulsive(robot_pose, scan)
        F_net = F_att + F_rep
        
        # Yerel minimum tespiti
        if self.detect_local_minimum(F_net, d_goal):
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0
            self.escape_mode = 'none'
        
        # Kaçış stratejisi
        if self.stuck_counter > APF_STUCK_THRESHOLD:
            F_net = self.apply_escape(F_net, scan, robot_pose)
        
        # Non-holonomic dönüşüm
        phi_F = np.arctan2(F_net[1], F_net[0])
        delta_phi = wrap_angle(phi_F - robot_pose.theta)
        
        # Açısal hız
        omega = APF_K_OMEGA * delta_phi
        
        # Doğrusal hız
        if abs(delta_phi) < np.pi / 2:
            F_mag = np.linalg.norm(F_net)
            v = V_MAX * np.cos(delta_phi) * min(F_mag / APF_F_REF, 1.0)
        else:
            v = 0.0
        
        # Saturasyon
        v = np.clip(v, 0.0, V_MAX)
        omega = np.clip(omega, -OMEGA_MAX, OMEGA_MAX)
        
        return float(v), float(omega)
```

### 9.2 VFH+ (`navigation/vfh.py`)

#### 9.2.1 Teori (Hızlı Özet)

1. **Polar histogram**: Robot etrafını 72 sektöre böl. Her LiDAR ışını yakın engele göre ağırlıkla katkı yapar.
2. **VFH+ engel genişlemesi**: Yakın engeller daha geniş açıyı kapatır (robot yarıçapı + güvenlik marjı).
3. **İkili histogram histerezisli**: İki eşik kullan, sektör salınımını önle.
4. **Vadi tespiti**: Ardışık açık sektör kümelerini bul.
5. **Geniş vs dar vadi**: Geniş ise hedefe yakın kenardan içeri, dar ise tam ortadan.
6. **Hedef seçimi**: En iyi vadinin temsil sektörünü seç.
7. **Kontrol**: Δφ ve histogram yoğunluğuna göre (v, ω) üret.

#### 9.2.2 ⚠️ Dikkat Edilecek Noktalar

1. **EKF pozu kullan**.
2. **Engel genişleme açısı**: `γ_i = arcsin(r_safety / d_i)`. d_i < r_safety ise tam panik → tüm histogramı doldur.
3. **Histerezis state'i sakla**: Son ikili histogramı `self.H_b_prev` olarak tut.
4. **Sektör modular aritmetiği**: 0-71 arası, sondan başa sarmalama.
5. **Hedef sektör hesabı**: `k_target = round(wrap(phi_goal - theta) / sector_res) % N_sectors`. Modular!
6. **Vadi bulma edge case**: Tüm histogram boşsa tek büyük vadi (0-71). Tümü doluysa hiç vadi yok → DUR.
7. **Filtrelenmiş LiDAR kullan**.

#### 9.2.3 Arayüz

```python
# src/navigation/vfh.py

import numpy as np
from typing import Tuple, List, Optional
from src.core.robot import RobotState
from src.core.utils import wrap_angle
from src.sensors.lidar import LidarScan
from src.config import (
    VFH_N_SECTORS, VFH_SECTOR_RES, VFH_SAFETY_MARGIN,
    VFH_TAU_LOW, VFH_TAU_HIGH, VFH_S_MAX, VFH_K_OMEGA,
    LIDAR_D_MAX, ROBOT_RADIUS,
    V_MAX, OMEGA_MAX, GOAL_TOLERANCE
)


class VFHNavigator:
    """VFH+ tabanlı reaktif navigatör."""
    
    def __init__(self, goal: Tuple[float, float]):
        self.goal = np.array(goal)
        self.H_b_prev = np.zeros(VFH_N_SECTORS, dtype=int)
        self.r_eff = ROBOT_RADIUS + VFH_SAFETY_MARGIN
    
    def build_histogram(self, scan: LidarScan) -> np.ndarray:
        """Polar histogram oluştur (VFH+ engel genişlemesi ile).
        
        Returns:
            H: Float histogram, shape (N_sectors,)
        """
        H = np.zeros(VFH_N_SECTORS)
        
        for alpha, d, is_max in zip(scan.angles, scan.ranges, scan.is_max_range):
            if is_max or d >= LIDAR_D_MAX:
                continue
            
            # Engel ağırlığı (yakın daha ağır)
            m = (LIDAR_D_MAX - d) ** 2
            
            # Engel genişleme açısı
            if d <= self.r_eff:
                # Robot zaten engele yapışık — tüm histogramı kapla
                gamma = np.pi
            else:
                gamma = np.arcsin(self.r_eff / d)
            
            # Hangi sektörlere katkı?
            # alpha robot çerçevesinde [-π, π]. Sektör indeksine çevir.
            k_center = int(((alpha + np.pi) / (2 * np.pi)) * VFH_N_SECTORS) % VFH_N_SECTORS
            
            n_sectors_affected = int(np.ceil(gamma / VFH_SECTOR_RES))
            
            for offset in range(-n_sectors_affected, n_sectors_affected + 1):
                k = (k_center + offset) % VFH_N_SECTORS
                H[k] += m
        
        return H
    
    def binarize_histogram(self, H: np.ndarray) -> np.ndarray:
        """Histerezisli ikili histogram."""
        H_b = self.H_b_prev.copy()
        for k in range(VFH_N_SECTORS):
            if H[k] > VFH_TAU_HIGH:
                H_b[k] = 1
            elif H[k] < VFH_TAU_LOW:
                H_b[k] = 0
            # Aksi halde önceki değeri koru
        
        self.H_b_prev = H_b
        return H_b
    
    def find_valleys(self, H_b: np.ndarray) -> List[Tuple[int, int]]:
        """Açık vadileri bul (ardışık 0'ların kümeleri).
        
        Returns:
            [(k_l, k_r), ...] — vadi kenar indeksleri.
            Wrap-around halinde vadi 0 sektörünü içerebilir.
        """
        valleys = []
        n = VFH_N_SECTORS
        
        # Tüm açıksa
        if np.all(H_b == 0):
            return [(0, n - 1)]
        # Tümü kapalıysa
        if np.all(H_b == 1):
            return []
        
        # Wrap-around için: histogramı iki kere arka arkaya tara
        doubled = np.concatenate([H_b, H_b])
        
        i = 0
        while i < 2 * n:
            if doubled[i] == 0:
                start = i
                while i < 2 * n and doubled[i] == 0:
                    i += 1
                end = i - 1
                
                # Sadece tek tarama'da görmüş olduğumuz vadileri sakla
                # (orijinal histogramda)
                if start < n:
                    actual_start = start % n
                    actual_end = end % n
                    if actual_end < actual_start:
                        # Wrap-around vadi
                        valleys.append((actual_start, actual_end))
                    else:
                        valleys.append((actual_start, actual_end))
            else:
                i += 1
        
        # Aynı vadi iki kez yazılmış olabilir, dedup
        valleys = list(set(valleys))
        return valleys
    
    def select_target_sector(
        self, 
        H_b: np.ndarray, 
        valleys: List[Tuple[int, int]], 
        robot_pose: RobotState
    ) -> Optional[int]:
        """Hedef yöne en uygun aday sektörü seç."""
        if not valleys:
            return None
        
        # Hedef yönünü hesapla
        dx = self.goal[0] - robot_pose.x
        dy = self.goal[1] - robot_pose.y
        phi_goal = np.arctan2(dy, dx)
        delta_to_goal = wrap_angle(phi_goal - robot_pose.theta)
        k_target = int(((delta_to_goal + np.pi) / (2 * np.pi)) * VFH_N_SECTORS) % VFH_N_SECTORS
        
        # Her vadi için aday sektör
        best_k = None
        best_dist = np.inf
        
        for (k_l, k_r) in valleys:
            # Vadi genişliği (wrap-around dikkate)
            if k_r >= k_l:
                width = k_r - k_l + 1
            else:
                width = (VFH_N_SECTORS - k_l) + k_r + 1
            
            if width > VFH_S_MAX:
                # Geniş vadi: hedef sektörüne yakın kenardan içeri
                # k_target hangi kenara yakın?
                dist_to_left = min(
                    (k_l - k_target) % VFH_N_SECTORS,
                    (k_target - k_l) % VFH_N_SECTORS
                )
                dist_to_right = min(
                    (k_r - k_target) % VFH_N_SECTORS,
                    (k_target - k_r) % VFH_N_SECTORS
                )
                if dist_to_left < dist_to_right:
                    k_c = (k_l + VFH_S_MAX // 2) % VFH_N_SECTORS
                else:
                    k_c = (k_r - VFH_S_MAX // 2) % VFH_N_SECTORS
            else:
                # Dar vadi: orta
                if k_r >= k_l:
                    k_c = (k_l + k_r) // 2
                else:
                    # Wrap-around
                    mid = (k_l + (k_r + VFH_N_SECTORS)) // 2
                    k_c = mid % VFH_N_SECTORS
            
            # k_c ile k_target arası mesafe (modular)
            dist = min(
                (k_c - k_target) % VFH_N_SECTORS,
                (k_target - k_c) % VFH_N_SECTORS
            )
            
            if dist < best_dist:
                best_dist = dist
                best_k = k_c
        
        return best_k
    
    def compute_command(
        self, 
        robot_pose: RobotState, 
        scan: LidarScan
    ) -> Tuple[float, float]:
        """(v, ω) kontrol komutu üret.
        
        Args:
            robot_pose: EKF tahmini
            scan: Filtrelenmiş LiDAR
        """
        pos = np.array([robot_pose.x, robot_pose.y])
        d_goal = np.linalg.norm(self.goal - pos)
        
        if d_goal < GOAL_TOLERANCE:
            return 0.0, 0.0
        
        # Histogram pipeline
        H = self.build_histogram(scan)
        H_b = self.binarize_histogram(H)
        valleys = self.find_valleys(H_b)
        k_star = self.select_target_sector(H_b, valleys, robot_pose)
        
        if k_star is None:
            # Hiçbir vadi yok — DUR (acil durum)
            return 0.0, 0.0
        
        # Robot çerçevesinde hedef yönü
        target_angle_robot = (k_star * VFH_SECTOR_RES) - np.pi
        delta_phi = target_angle_robot
        
        # Açısal hız
        omega = VFH_K_OMEGA * delta_phi
        omega = np.clip(omega, -OMEGA_MAX, OMEGA_MAX)
        
        # Doğrusal hız: histogram yoğunluğu + yönelme faktörü
        H_max = np.max(H) if np.max(H) > 0 else 1.0
        density_factor = max(0.0, 1.0 - H[k_star] / H_max)
        steering_factor = max(0.0, 1.0 - abs(delta_phi) / np.pi)
        v = V_MAX * density_factor * steering_factor
        v = np.clip(v, 0.0, V_MAX)
        
        return float(v), float(omega)
```

---

## 10. Senaryolar (`scenarios/`)

### 10.1 Engel Veri Yapısı

```python
# src/scenarios/definitions.py

from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np


@dataclass
class Obstacle:
    """Engelin temel sınıfı. Alt sınıflar ray_intersect implement etmeli."""
    
    def ray_intersect(self, ox: float, oy: float, phi: float) -> Optional[float]:
        raise NotImplementedError


@dataclass
class CircleObstacle(Obstacle):
    cx: float
    cy: float
    r: float
    
    def ray_intersect(self, ox: float, oy: float, phi: float) -> Optional[float]:
        from src.sensors.lidar import intersect_ray_circle  # avoid circular
        return intersect_ray_circle(ox, oy, phi, self.cx, self.cy, self.r)


@dataclass
class RectangleObstacle(Obstacle):
    cx: float
    cy: float
    w: float
    h: float
    
    def ray_intersect(self, ox: float, oy: float, phi: float) -> Optional[float]:
        from src.sensors.lidar import intersect_ray_rectangle
        return intersect_ray_rectangle(ox, oy, phi, self.cx, self.cy, self.w, self.h)


@dataclass
class Scenario:
    name: str
    world_size: Tuple[float, float]
    start: Tuple[float, float, float]    # x, y, theta
    goal: Tuple[float, float]
    obstacles: List[Obstacle]
    max_time: float = 60.0
    goal_tolerance: float = 0.3
```

### 10.2 Senaryo Tanımları

```python
# src/scenarios/definitions.py (devam)

import numpy as np

def make_scenario_s1() -> Scenario:
    """S1: Standart depo (10 engel, karışık geometri)."""
    obstacles = [
        CircleObstacle(6, 5, 0.5),
        CircleObstacle(10, 7, 0.6),
        RectangleObstacle(4, 10, 1.5, 0.8),
        RectangleObstacle(12, 12, 1.0, 1.2),
        CircleObstacle(8, 14, 0.7),
        CircleObstacle(15, 6, 0.5),
        RectangleObstacle(14, 15, 0.8, 1.5),
        CircleObstacle(5, 15, 0.6),
        RectangleObstacle(11, 4, 1.0, 0.6),
        CircleObstacle(16, 11, 0.5),
    ]
    return Scenario(
        name="S1_warehouse",
        world_size=(20.0, 20.0),
        start=(2.0, 2.0, np.pi/4),
        goal=(18.0, 18.0),
        obstacles=obstacles
    )


def make_scenario_s2() -> Scenario:
    """S2: Dar geçit (APF vs VFH ayrımını test eder)."""
    obstacles = [
        # İki büyük duvar (geçit oluşturur)
        RectangleObstacle(8, 6, 4.0, 3.0),     # Alt sol duvar
        RectangleObstacle(8, 14, 4.0, 3.0),    # Üst sol duvar
        RectangleObstacle(14, 4, 1.0, 4.0),    # Alt sağ engel
        RectangleObstacle(14, 16, 1.0, 4.0),   # Üst sağ engel
        # 6 küçük daire engel
        CircleObstacle(6, 12, 0.4),
        CircleObstacle(6, 8, 0.4),
        CircleObstacle(11, 9.5, 0.4),          # Geçidin tam ortası 1
        CircleObstacle(11, 10.5, 0.4),         # Geçidin tam ortası 2
        CircleObstacle(16, 8, 0.4),
        CircleObstacle(16, 12, 0.4),
    ]
    return Scenario(
        name="S2_corridor",
        world_size=(20.0, 20.0),
        start=(2.0, 10.0, 0.0),
        goal=(18.0, 10.0),
        obstacles=obstacles
    )


def make_scenario_s3() -> Scenario:
    """S3: U-tuzak (yerel minimum problemi)."""
    obstacles = [
        # U şekli
        RectangleObstacle(10, 5, 0.5, 4.0),    # U'nun sol kolu
        RectangleObstacle(12, 5, 0.5, 4.0),    # U'nun sağ kolu
        RectangleObstacle(11, 7, 2.5, 0.5),    # U'nun dibi
        # 7 ek engel
        CircleObstacle(5, 10, 0.5),
        CircleObstacle(15, 10, 0.5),
        RectangleObstacle(7, 15, 1.5, 0.8),
        RectangleObstacle(14, 15, 1.5, 0.8),
        CircleObstacle(10, 17, 0.6),
        CircleObstacle(4, 6, 0.5),
        CircleObstacle(16, 6, 0.5),
    ]
    return Scenario(
        name="S3_utrap",
        world_size=(20.0, 20.0),
        start=(2.0, 2.0, 0.0),
        goal=(18.0, 2.0),
        obstacles=obstacles
    )


ALL_SCENARIOS = {
    "S1": make_scenario_s1,
    "S2": make_scenario_s2,
    "S3": make_scenario_s3,
}
```

### 10.3 Senaryo Doğrulama

```python
# src/scenarios/validation.py

def validate_scenario(scenario: Scenario) -> None:
    """Senaryo şartlarını doğrula. Hata varsa AssertionError fırlatır."""
    
    # 1. En az 10 engel (ödev şartı)
    assert len(scenario.obstacles) >= 10, f"En az 10 engel gerekli, {len(scenario.obstacles)} bulundu"
    
    # 2. Başlangıç engel içinde değil
    start_pos = (scenario.start[0], scenario.start[1])
    for obs in scenario.obstacles:
        assert not point_in_obstacle(start_pos, obs), f"Başlangıç engel içinde: {obs}"
    
    # 3. Hedef engel içinde değil
    for obs in scenario.obstacles:
        assert not point_in_obstacle(scenario.goal, obs), f"Hedef engel içinde: {obs}"
    
    # 4. Tüm engeller dünya sınırları içinde
    W, H = scenario.world_size
    for obs in scenario.obstacles:
        if isinstance(obs, CircleObstacle):
            assert (obs.cx - obs.r >= 0 and obs.cx + obs.r <= W and
                    obs.cy - obs.r >= 0 and obs.cy + obs.r <= H), f"Engel sınır dışı: {obs}"
        elif isinstance(obs, RectangleObstacle):
            assert (obs.cx - obs.w/2 >= 0 and obs.cx + obs.w/2 <= W and
                    obs.cy - obs.h/2 >= 0 and obs.cy + obs.h/2 <= H), f"Engel sınır dışı: {obs}"


def point_in_obstacle(point: Tuple[float, float], obs: Obstacle) -> bool:
    """Nokta engel içinde mi?"""
    px, py = point
    if isinstance(obs, CircleObstacle):
        return (px - obs.cx)**2 + (py - obs.cy)**2 <= obs.r**2
    elif isinstance(obs, RectangleObstacle):
        return (abs(px - obs.cx) <= obs.w/2 and 
                abs(py - obs.cy) <= obs.h/2)
    return False
```

---

## 11. Metrikler ve Analiz (`analysis/`)

### 11.1 Temel Metrikler

```python
# src/analysis/metrics.py

import numpy as np
from dataclasses import dataclass
from typing import List
from src.core.utils import wrap_angle


@dataclass
class RunMetrics:
    """Tek bir simülasyon koşturmasının metrikleri."""
    success: bool
    time_to_goal: float          # [s], başarısızsa max_time
    path_length: float           # [m]
    min_obstacle_distance: float # [m]
    rms_omega: float             # [rad/s], pürüzsüzlük
    
    # Lokalizasyon metrikleri
    rmse_pos_dr: float
    rmse_pos_ekf: float
    mae_pos_dr: float
    mae_pos_ekf: float
    rmse_theta_dr: float
    rmse_theta_ekf: float
    max_error_dr: float
    max_error_ekf: float


def compute_position_error(true_pose: np.ndarray, est_pose: np.ndarray) -> np.ndarray:
    """Tek adım pozisyon Öklid hatası.
    
    Args:
        true_pose: Shape (3,) — [x, y, theta]
        est_pose:  Shape (3,) — [x_hat, y_hat, theta_hat]
    """
    return np.sqrt((true_pose[0] - est_pose[0])**2 + 
                   (true_pose[1] - est_pose[1])**2)


def compute_theta_error(true_theta: float, est_theta: float) -> float:
    """Açı sarmalı yönelim hatası (mutlak)."""
    return abs(wrap_angle(true_theta - est_theta))


def rmse(values: np.ndarray) -> float:
    """Root Mean Square (zaten hata değerlerinin üzerinde)."""
    return float(np.sqrt(np.mean(values ** 2)))


def mae(values: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(values)))


def compute_path_length(positions: np.ndarray) -> float:
    """Toplam yol uzunluğu.
    
    Args:
        positions: Shape (T, 2) — zaman içindeki (x, y) izleri
    """
    diffs = np.diff(positions, axis=0)
    segments = np.sqrt(np.sum(diffs**2, axis=1))
    return float(np.sum(segments))


def compute_min_obstacle_distance(
    positions: np.ndarray, 
    obstacles: List
) -> float:
    """Robotun engellerle olan en yakın mesafesi (tüm yol boyunca min)."""
    min_d = np.inf
    for pos in positions:
        for obs in obstacles:
            d = distance_point_to_obstacle(pos, obs)
            min_d = min(min_d, d)
    return float(min_d)


def aggregate_monte_carlo(runs: List[RunMetrics]) -> dict:
    """N koşturmanın istatistiklerini hesapla."""
    return {
        "n_runs": len(runs),
        "success_rate": sum(r.success for r in runs) / len(runs),
        "time_to_goal": {
            "mean": np.mean([r.time_to_goal for r in runs]),
            "std": np.std([r.time_to_goal for r in runs]),
        },
        "path_length": {
            "mean": np.mean([r.path_length for r in runs]),
            "std": np.std([r.path_length for r in runs]),
        },
        "rmse_pos_ekf": {
            "mean": np.mean([r.rmse_pos_ekf for r in runs]),
            "std": np.std([r.rmse_pos_ekf for r in runs]),
        },
        "rmse_pos_dr": {
            "mean": np.mean([r.rmse_pos_dr for r in runs]),
            "std": np.std([r.rmse_pos_dr for r in runs]),
        },
        "ekf_improvement": {
            "mean": np.mean([
                (1 - r.rmse_pos_ekf / r.rmse_pos_dr) * 100 
                for r in runs if r.rmse_pos_dr > 0
            ]),
        }
    }
```

---

## 12. Görselleştirme (`visualization/`)

### 12.1 Grafik Standartları (`visualization/styles.py`)

```python
# src/visualization/styles.py

import matplotlib.pyplot as plt
from src.config import FIGURE_DPI


def setup_plot(ax, title: str, xlabel: str, ylabel: str, legend_loc: str = 'best'):
    """Tüm grafiklere ortak stil uygula (ödev şartı: başlık, eksen, birim, legend)."""
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc=legend_loc, fontsize=9)
    ax.tick_params(labelsize=9)


def configure_axis_equal(ax, world_size):
    """Dünya görselleri için kare aspect ratio."""
    ax.set_xlim(0, world_size[0])
    ax.set_ylim(0, world_size[1])
    ax.set_aspect('equal')
```

### 12.2 Post-run Grafikler

```python
# src/visualization/plots.py

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from src.config import (
    COLOR_TRUE, COLOR_DR, COLOR_EKF, COLOR_OBSTACLE,
    COLOR_START, COLOR_GOAL, FIGURE_DPI
)


def plot_environment(scenario, save_path=None):
    """G1: Ortam haritası (ödev 6.1).
    
    Üstten görünüş, engeller, başlangıç, hedef.
    """
    fig, ax = plt.subplots(figsize=(8, 8), dpi=FIGURE_DPI)
    
    # Engeller
    for obs in scenario.obstacles:
        if obs.__class__.__name__ == 'CircleObstacle':
            ax.add_patch(patches.Circle(
                (obs.cx, obs.cy), obs.r,
                facecolor=COLOR_OBSTACLE, edgecolor='black', alpha=0.7,
                label='Engel' if obs == scenario.obstacles[0] else ""
            ))
        elif obs.__class__.__name__ == 'RectangleObstacle':
            ax.add_patch(patches.Rectangle(
                (obs.cx - obs.w/2, obs.cy - obs.h/2), obs.w, obs.h,
                facecolor=COLOR_OBSTACLE, edgecolor='black', alpha=0.7
            ))
    
    # Başlangıç (yeşil daire)
    ax.plot(scenario.start[0], scenario.start[1], 'o', 
            color=COLOR_START, markersize=15, label='Başlangıç')
    # Yön ok'u
    ax.arrow(scenario.start[0], scenario.start[1], 
             0.5 * np.cos(scenario.start[2]), 0.5 * np.sin(scenario.start[2]),
             head_width=0.2, color=COLOR_START)
    
    # Hedef (kırmızı yıldız)
    ax.plot(scenario.goal[0], scenario.goal[1], '*', 
            color=COLOR_GOAL, markersize=20, label='Hedef')
    
    setup_plot(ax, f"Senaryo {scenario.name}: Ortam Haritası",
               "x [m]", "y [m]")
    configure_axis_equal(ax, scenario.world_size)
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_path_comparison(scenario, true_path, dr_path, ekf_path, save_path=None):
    """G2: Yol karşılaştırması (ödev 6.2).
    
    Aynı eksende: ground truth, dead reckoning, EKF.
    """
    fig, ax = plt.subplots(figsize=(8, 8), dpi=FIGURE_DPI)
    
    # Engeller
    _draw_obstacles(ax, scenario.obstacles)
    
    # Yollar
    ax.plot(true_path[:, 0], true_path[:, 1], '-', 
            color=COLOR_TRUE, linewidth=2, label='Gerçek yol (Ground Truth)')
    ax.plot(dr_path[:, 0], dr_path[:, 1], '--', 
            color=COLOR_DR, linewidth=1.5, label='Dead Reckoning tahmini')
    ax.plot(ekf_path[:, 0], ekf_path[:, 1], '-', 
            color=COLOR_EKF, linewidth=1.5, label='EKF tahmini')
    
    # Başlangıç/hedef
    ax.plot(*scenario.start[:2], 'o', color=COLOR_START, markersize=12)
    ax.plot(*scenario.goal, '*', color=COLOR_GOAL, markersize=18)
    
    setup_plot(ax, f"Yol Karşılaştırması — {scenario.name}",
               "x [m]", "y [m]")
    configure_axis_equal(ax, scenario.world_size)
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_lidar_raw_filtered(scan_raw, scan_filtered, save_path=None):
    """G3: LiDAR ham vs filtrelenmiş (ödev 6.3)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), 
                              subplot_kw={'projection': 'polar'}, dpi=FIGURE_DPI)
    
    axes[0].scatter(scan_raw.angles, scan_raw.ranges, c='red', s=5)
    axes[0].set_title("Ham LiDAR Verisi", fontsize=12)
    axes[0].set_ylabel("Mesafe [m]", fontsize=10)
    
    axes[1].scatter(scan_filtered.angles, scan_filtered.ranges, c='blue', s=5)
    axes[1].set_title("Filtrelenmiş LiDAR Verisi", fontsize=12)
    axes[1].set_ylabel("Mesafe [m]", fontsize=10)
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_localization_time_series(times, true_states, dr_states, ekf_states, save_path=None):
    """G4: x(t), y(t), θ(t) (ödev 6.4)."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, dpi=FIGURE_DPI)
    
    labels = ['x [m]', 'y [m]', 'θ [rad]']
    titles = ['Pozisyon x', 'Pozisyon y', 'Yönelim θ']
    
    for i in range(3):
        axes[i].plot(times, true_states[:, i], '-', color=COLOR_TRUE, 
                     linewidth=1.5, label='Gerçek')
        axes[i].plot(times, dr_states[:, i], '--', color=COLOR_DR, 
                     linewidth=1.2, label='Dead Reckoning')
        axes[i].plot(times, ekf_states[:, i], '-', color=COLOR_EKF, 
                     linewidth=1.2, label='EKF')
        setup_plot(axes[i], titles[i], "Zaman [s]" if i == 2 else "", labels[i])
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_error_time_series(times, e_pos_dr, e_pos_ekf, rmse_dr, rmse_ekf, save_path=None):
    """G5: Hata zaman serisi (ödev 6.5)."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=FIGURE_DPI)
    
    ax.plot(times, e_pos_dr, color=COLOR_DR, linewidth=1.5, 
            label=f'Dead Reckoning (RMSE = {rmse_dr:.3f} m)')
    ax.plot(times, e_pos_ekf, color=COLOR_EKF, linewidth=1.5, 
            label=f'EKF (RMSE = {rmse_ekf:.3f} m)')
    
    setup_plot(ax, "Pozisyon Hatası Zaman Serisi",
               "Zaman [s]", "Hata [m]")
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_occupancy_grid_evolution(grid_snapshots, save_path=None):
    """G6: Occupancy grid evrimi (3 snapshot)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=FIGURE_DPI)
    titles = ['t = 0% (Başlangıç)', 't = 50% (Orta)', 't = 100% (Son)']
    
    for ax, snap, title in zip(axes, grid_snapshots, titles):
        prob = logodds_to_prob(snap)
        ax.imshow(prob, cmap='gray_r', origin='lower', vmin=0, vmax=1,
                  extent=[0, 20, 0, 20])
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_covariance_ellipses(positions, covariances, scenario, save_path=None):
    """G9: EKF kovaryans elipsi evrimi (bonus)."""
    # Her 50 adımda bir elips çiz
    fig, ax = plt.subplots(figsize=(10, 10), dpi=FIGURE_DPI)
    _draw_obstacles(ax, scenario.obstacles)
    
    ax.plot(positions[:, 0], positions[:, 1], '-', color=COLOR_EKF, alpha=0.5)
    
    for i in range(0, len(positions), 50):
        P_xy = covariances[i][:2, :2]
        _draw_ellipse(ax, positions[i, :2], P_xy, n_std=2.0)
    
    setup_plot(ax, "EKF Belirsizlik Evrimi (2σ Elipsleri)",
               "x [m]", "y [m]")
    configure_axis_equal(ax, scenario.world_size)
    
    if save_path:
        fig.savefig(save_path, bbox_inches='tight')
    return fig


# Yardımcılar
def _draw_obstacles(ax, obstacles):
    for obs in obstacles:
        if obs.__class__.__name__ == 'CircleObstacle':
            ax.add_patch(patches.Circle(
                (obs.cx, obs.cy), obs.r,
                facecolor=COLOR_OBSTACLE, edgecolor='black', alpha=0.6))
        elif obs.__class__.__name__ == 'RectangleObstacle':
            ax.add_patch(patches.Rectangle(
                (obs.cx - obs.w/2, obs.cy - obs.h/2), obs.w, obs.h,
                facecolor=COLOR_OBSTACLE, edgecolor='black', alpha=0.6))


def _draw_ellipse(ax, center, cov, n_std=2.0):
    """2D Gauss kovaryansından elips çiz."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(eigvals)
    ax.add_patch(patches.Ellipse(
        center, width, height, angle=angle,
        edgecolor='red', facecolor='none', alpha=0.4
    ))
```

### 12.3 Canlı Animasyon (Opsiyonel ama Önerilir)

```python
# src/visualization/live_animation.py

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# matplotlib FuncAnimation kullan
# Her frame'de:
#   - Robot konumu (üçgen)
#   - LiDAR ışınları (kırmızı çizgiler)
#   - Yol izi (mavi)
#   - Engeller (gri)
#   - EKF kovaryans elipsi
# Mp4 olarak da kaydet
```

---

## 13. Orkestratör (`main.py`)

```python
# src/main.py

import numpy as np
from typing import Dict, Any
from src.config import DT, MAX_SIM_TIME
from src.core.robot import Robot, RobotState
from src.sensors.lidar import Lidar
from src.sensors.imu import IMU
from src.sensors.encoder import Encoder
from src.localization.dead_reckoning import DeadReckoning
from src.localization.ekf import EKF
from src.mapping.occupancy_grid import OccupancyGrid
from src.navigation.apf import APFNavigator
from src.navigation.vfh import VFHNavigator
from src.scenarios.definitions import Scenario
from src.scenarios.validation import validate_scenario


def run_simulation(
    scenario: Scenario,
    navigator_type: str = 'APF',     # 'APF' veya 'VFH'
    seed: int = 42,
    enable_mapping: bool = True,
    verbose: bool = False
) -> Dict[str, Any]:
    """Tek bir simülasyon koşturması.
    
    Args:
        scenario: Senaryo nesnesi
        navigator_type: 'APF' veya 'VFH'
        seed: Rastgele tohum (tekrarlanabilirlik)
        enable_mapping: Occupancy grid aktif mi?
        verbose: Adım adım log
    
    Returns:
        Sonuç sözlüğü:
            - 'success': bool
            - 'true_states': (T, 3) array
            - 'dr_states': (T, 3) array
            - 'ekf_states': (T, 3) array
            - 'ekf_covariances': (T, 3, 3) array
            - 'grid_snapshots': [grid_0%, grid_50%, grid_100%]
            - 'commands': (T, 2) — (v, omega) izi
            - 'times': (T,) array
            - 'time_to_goal': float
    """
    validate_scenario(scenario)
    rng = np.random.default_rng(seed)
    
    # === Setup ===
    start_state = RobotState(*scenario.start)
    
    robot_true = Robot(start_state)
    dr = DeadReckoning(start_state)
    ekf = EKF(start_state)
    
    lidar = Lidar(rng=rng)
    imu = IMU(rng=rng)
    encoder = Encoder(rng=rng)
    
    grid = OccupancyGrid() if enable_mapping else None
    
    if navigator_type == 'APF':
        navigator = APFNavigator(scenario.goal, rng=rng)
    elif navigator_type == 'VFH':
        navigator = VFHNavigator(scenario.goal)
    else:
        raise ValueError(f"Bilinmeyen navigator_type: {navigator_type}")
    
    # === Logging arrays ===
    n_steps = int(scenario.max_time / DT)
    true_states = []
    dr_states = []
    ekf_states = []
    ekf_covs = []
    commands = []
    times = []
    grid_snapshots = []
    
    # === Main loop ===
    goal_reached = False
    for step in range(n_steps):
        t = step * DT
        
        # 1. Sense (ground truth pozdan)
        scan_raw = lidar.scan(robot_true.state, scenario.obstacles)
        scan_filtered = Lidar.filter(scan_raw)
        z_imu = imu.measure(robot_true.state)
        
        # 2. Plan/Navigate (EKF poz ile)
        v_cmd, omega_cmd = navigator.compute_command(ekf.get_state(), scan_filtered)
        
        # 3. Goal check (true pozdan, kesin sonuç için)
        pos = np.array([robot_true.state.x, robot_true.state.y])
        d_goal = np.linalg.norm(np.array(scenario.goal) - pos)
        if d_goal < scenario.goal_tolerance:
            goal_reached = True
            if verbose:
                print(f"Goal reached at t={t:.2f}s")
            break
        
        # 4. Encoder ölçümü (komutun gürültülü hali)
        v_enc, omega_enc = encoder.measure(v_cmd, omega_cmd)
        
        # 5. Step ground truth (gerçek komut, gürültüsüz)
        robot_true.step(v_cmd, omega_cmd)
        
        # 6. Step DR ve EKF (encoder ölçümü ile)
        dr.update(v_enc, omega_enc)
        ekf.step(v_enc, omega_enc, z_imu)
        
        # 7. Map update (EKF poz ile)
        if grid is not None:
            grid.update(ekf.get_state(), scan_filtered)
        
        # 8. Log
        true_states.append(robot_true.state.as_array())
        dr_states.append(dr.state.as_array())
        ekf_states.append(ekf.get_state().as_array())
        ekf_covs.append(ekf.get_covariance())
        commands.append([v_cmd, omega_cmd])
        times.append(t)
        
        # 9. Grid snapshots
        if grid is not None and step in [0, n_steps // 2, n_steps - 1]:
            grid_snapshots.append(grid.grid.copy())
    
    return {
        'success': goal_reached,
        'true_states': np.array(true_states),
        'dr_states': np.array(dr_states),
        'ekf_states': np.array(ekf_states),
        'ekf_covariances': np.array(ekf_covs),
        'grid_snapshots': grid_snapshots,
        'commands': np.array(commands),
        'times': np.array(times),
        'time_to_goal': times[-1] if goal_reached else scenario.max_time,
    }
```

---

## 14. Test ve Doğrulama

### 14.1 Birim Testleri

```python
# tests/test_ekf.py — bkz §7.2.4
# tests/test_robot.py — bkz §5.4
# tests/test_lidar.py — bkz altta

# tests/test_lidar.py örnek
def test_lidar_circle_intersection():
    """Robot (0,0)'da, daire (5,0,r=1) — beklenen mesafe 4.0"""
    from src.sensors.lidar import intersect_ray_circle
    t = intersect_ray_circle(0, 0, 0.0, 5.0, 0.0, 1.0)
    assert abs(t - 4.0) < 1e-6

def test_lidar_no_intersection():
    """Işın engele rastlamıyor."""
    from src.sensors.lidar import intersect_ray_circle
    t = intersect_ray_circle(0, 0, np.pi/2, 5.0, 0.0, 1.0)
    assert t is None
```

### 14.2 Entegrasyon Testleri

```python
# tests/test_integration.py

def test_s1_apf_success():
    """S1 senaryosu, APF, seed=42 → başarılı olmalı."""
    from src.main import run_simulation
    from src.scenarios.definitions import make_scenario_s1
    
    result = run_simulation(make_scenario_s1(), 'APF', seed=42)
    assert result['success']
    assert result['time_to_goal'] < 50.0

def test_ekf_better_than_dr():
    """EKF, DR'dan kesinlikle daha iyi performans göstermeli."""
    from src.analysis.metrics import rmse, compute_position_error
    
    result = run_simulation(make_scenario_s1(), 'APF', seed=42)
    # ... (compute RMSE for both)
    assert rmse_ekf < rmse_dr * 0.8   # En az %20 iyileşme
```

---

## 15. Debug Rehberi

### "Eğer X olursa Y'dir"

| Belirti | Olası Sebep | Çözüm |
|---|---|---|
| Robot kendi etrafında deli gibi dönüyor | Açı sarması atlandı | EKF update ve navigator'da `wrap_angle` kullan |
| EKF, DR'dan kötü performans veriyor | Q veya R yanlış boyutlandırılmış | Sigma değerlerini config'den kontrol et |
| Kovaryans matrisi negatif eigenvalue veriyor | Pozitif tanımlılık kaybı | `P = 0.5 * (P + P.T)` simetrize ekle |
| LiDAR çıktısı tek bir mesafede saplanmış | `is_max_range` flag'i kullanılmıyor | Hayalet engel önleme bayrağını kontrol et |
| Occupancy grid'de duvar gibi yapay engel sırası | LiDAR menzilinde son hücre engel işaretleniyor | `is_max=True` durumunu doğru handle et |
| Robot engele çarpıyor | k_rep çok düşük | k_rep'i 100'den 200'e çıkar |
| Robot hedefin etrafında osilasyon yapıyor | k_att çok yüksek veya tolerance çok küçük | k_att=1.0 yapın, tolerance=0.3'e çıkarın |
| APF U-tuzakta sonsuza kadar takılı | Kaçış stratejisi devreye girmiyor | `stuck_counter` mantığını kontrol et |
| VFH'de "no valley found" hatası | Tüm histogram bloke | Robot engelin içinde, simülasyonda bug |
| Grid transpoze görünüyor | `grid[i, j]` kullanılmış | `grid[j, i]` (NumPy konvansiyonu) |
| Çok yavaş simülasyon | Saf Python Bresenham | Numba @jit veya batch ray-cast |
| Aynı seed farklı sonuç veriyor | Tohum tek `np.random.default_rng()` ile yönetilmemiş | Tüm rastgelelik tek RNG'den geçsin |
| Animasyon yavaş | Matplotlib backend | `matplotlib.use('Agg')` ile non-interactive yap |

### Sayısal Sıhhat Kontrolleri

Şu durumları aktif olarak yakalayacak assertion'lar ekle:

```python
# Robot adım sonrası
assert -np.pi <= robot.state.theta <= np.pi, f"θ sarılmamış: {robot.state.theta}"

# EKF her step sonrası
eigvals = np.linalg.eigvalsh(ekf.P)
assert np.all(eigvals > -1e-9), f"P pozitif tanımlı değil: {eigvals}"

# LiDAR scan sonrası
assert np.all(scan.ranges >= LIDAR_D_MIN)
assert np.all(scan.ranges <= LIDAR_D_MAX)

# Komut sonrası
assert 0 <= v_cmd <= V_MAX
assert -OMEGA_MAX <= omega_cmd <= OMEGA_MAX
```

---

## 16. Sanity Check Değerleri

### 16.1 Beklenen Birim Test Sonuçları

| Test | Beklenen |
|---|---|
| Robot düz çizgi, v=1, t=1s | (1.0, 0.0, 0.0) |
| LiDAR robot (0,0), daire (5,0,r=1), açı=0 | d ≈ 4.0 ± 0.05 (gürültü ile) |
| EKF predict R=∞ (ölçüm güvenilmez) | DR ile aynı sonuç |

### 16.2 Beklenen Senaryo Sonuçları (Nominal Gürültü, 10 Koşturma)

| Senaryo | Yöntem | Başarı | RMSE_pos EKF | RMSE_pos DR | EKF iyileşme |
|---|---|---|---|---|---|
| S1 | APF | 9-10/10 | 0.15-0.25 m | 0.40-0.70 m | %40-60 |
| S1 | VFH | 9-10/10 | 0.15-0.25 m | 0.40-0.70 m | %40-60 |
| S2 | APF | 3-6/10 | 0.20-0.35 m | 0.50-0.80 m | %40-60 |
| S2 | VFH | 8-10/10 | 0.15-0.25 m | 0.40-0.70 m | %40-60 |
| S3 | APF | 5-7/10 (kaçışla) | 0.20-0.40 m | 0.50-0.90 m | %40-60 |
| S3 | VFH | 8-10/10 | 0.15-0.30 m | 0.45-0.75 m | %40-60 |

**Sonuçlar bu aralık dışındaysa**:
- EKF iyileşme < %20 → Q veya R hesabında bug
- Başarı oranı < %50 (S1) → navigasyon parametrelerinde bug
- Başarı oranı 0 → kontrol döngüsünde mimari hata

---

## 17. Tekrarlanabilirlik

### 17.1 Tohum Yönetimi

```python
# Tüm rastgelelik tek bir RNG'den geçer
rng = np.random.default_rng(seed)

# Lidar, IMU, Encoder, APF (kick) hep aynı rng'yi alır
# Bu sayede aynı seed → aynı sonuç (deterministik)
```

### 17.2 Çevre Listesi (`requirements.txt`)

```
numpy==1.24.0
matplotlib==3.7.0
scipy==1.10.0
pytest==7.3.0
pyyaml==6.0
```

Spesifik versiyonlar pin'lendi — eğitmen aynı sonuçları üretebilir.

### 17.3 Çalıştırma Komutu

```bash
# Tek koşturma
python -m src.main --scenario S1 --navigator APF --seed 42

# Monte Carlo
python scripts/run_monte_carlo.py

# Tüm grafikleri üret
python scripts/generate_figures.py
```

---

## 18. Implementation Sırası (Önerilen)

Claude Code'a şu sırayla yaptırılması önerilir:

1. **Setup** (klasör yapısı + `config.py` + `utils.py`)
2. **Robot modeli** (`robot.py` + testi)
3. **Senaryolar** (`scenarios/definitions.py` + doğrulama)
4. **LiDAR** (`sensors/lidar.py` + testi — kesişim formülleri kritik)
5. **IMU + Encoder** (basit, hızlı)
6. **Dead Reckoning** (baseline olarak çalışmalı)
7. **EKF** (`localization/ekf.py` — en hassas modül)
8. **Görselleştirme temel** (`plot_environment`, `plot_path_comparison`)
9. **Main orkestratör** (yalnız DR + EKF + dummy nav, çalışmalı)
10. **APF** (`navigation/apf.py`)
11. **Occupancy Grid** (`mapping/`)
12. **VFH+** (`navigation/vfh.py` — en karmaşık)
13. **Metrikler** (`analysis/metrics.py`)
14. **Animasyon** (opsiyonel görsellik)
15. **Monte Carlo scripti**
16. **Gürültü dayanıklılık scripti**
17. **README + rapor görselleri**

**Her adımdan sonra ilgili test geçmeli.** Bir sonraki adıma geçmeden önce mevcut adım çalışmalı.

---

## 19. AI Kullanım Beyanı Şablonu

Rapor için, ödevin §2.1 örneğini takip eden bir beyan:

```markdown
## Yapay Zeka Kullanım Beyanı

Kullanılan yapay zeka araçları: Claude (Sonnet 4.7), Claude Code.

Yapay zekanın kullanıldığı bölümler:
- Proje mimarisi ve modül tasarımının formüle edilmesi
- Matematiksel modelin (EKF Jacobian'ları, APF/VFH formülasyonları) 
  türetilmesinde yardımcı doğrulama
- Python kod implementasyonunun ilk taslağının üretilmesi
- README ve rapor metninin dil açısından düzenlenmesi

Öğrencinin kendi katkıları:
- Proje senaryosunun tasarımı (3 senaryo: Standart Depo, Dar Geçit, U-Tuzak)
- Engel yerleşimlerinin ve test parametrelerinin belirlenmesi
- Kodların test edilmesi, çalıştırılması ve düzeltmelerin yapılması
- Monte Carlo deneylerinin tasarlanması ve sonuçların yorumlanması
- Tüm grafiklerin üretilmesi, hata analizinin yapılması
- Rapor değerlendirme bölümlerinin yazılması

Açıklama: Yapay zeka araçları yardımcı araç olarak kullanılmıştır. 
Nihai kod, deney sonuçları ve rapor değerlendirmeleri öğrenci tarafından 
kontrol edilerek teslim edilmiştir.
```

---

## 20. Teslim Listesi

Ödev §9 gereği teslim edilecekler:

- [ ] **GitHub deposu** (public)
- [ ] **PDF rapor** (sayfa sınırı yok)
  - [ ] Giriş ve senaryo tanımı
  - [ ] Kullanılan yöntemler (EKF, APF, VFH, Occupancy Grid)
  - [ ] Sonuçlar ve grafikler (G1-G5 zorunlu, G6-G9 bonus)
  - [ ] Hata analizi ve tartışma
  - [ ] Kaynaklar (IEEE veya APA)
  - [ ] AI kullanım beyanı
- [ ] **Tam çalışan Python kodu** (`src/` klasörü)
- [ ] **Görsel çıktılar** (`results/figures/`)
- [ ] **README.md**
  - [ ] Proje tanımı
  - [ ] Klasör yapısı
  - [ ] Kurulum talimatları (`pip install -r requirements.txt`)
  - [ ] Çalıştırma örnekleri
  - [ ] Sonuçların özeti
- [ ] **`requirements.txt`**
- [ ] **`.gitignore`**

---

## EK A: Modüller Arası Bağımlılık Grafiği

```
config.py
   ↑
core/utils.py ────────────────────────┐
   ↑                                   │
core/robot.py ─────┐                  │
                   │                   │
sensors/*.py ──────┼───────────────┐  │
                   │                │  │
localization/*.py ─┼─→ uses Robot   │  │
                   │                │  │
navigation/*.py ───┘                │  │
                                    │  │
mapping/*.py ────→ uses LidarScan ──┘  │
                                       │
scenarios/*.py ───→ uses Obstacle ─────┘
                       
main.py ─────→ uses everything
```

**Döngüsel bağımlılık yok**, modüler test mümkün.

---

## EK B: Performans Beklentileri

| Operasyon | Hedef |
|---|---|
| Tek simülasyon adımı | < 20 ms |
| 60 s tam koşturma (600 adım) | < 15 s |
| Monte Carlo (120 koşturma) | < 30 dk |
| Tüm grafiklerin üretilmesi | < 2 dk |

Bu hedefler tutmuyorsa profile et — büyük olasılıkla saf Python döngülerde Numba/vektorize gerekiyor.

---

## SON NOT

Bu spec, Claude Code'a verildiğinde **her modülün ayrı ayrı** implement edilmesi ve **her adımın testinin** geçirilmesi beklenir. Spec uzun ama gereksiz değil — her satırın bir nedeni var. Kafa karışırsa:

1. **Mimari tutarsızlık** mı? → §2 Veri Akışı'na geri dön
2. **Bir denklemde** mi? → İlgili §5/§7/§9 bölümüne bak, türetme gösterilmiş
3. **Bug debug** mı? → §15 Debug Rehberi
4. **Sayısal tutarsızlık** mı? → §16 Sanity Check

**Tüm matematik, parametre değerleri ve mimari kararlar bu dokümandadır. Herhangi bir kararı değiştirirken bu doküman güncellenmelidir.**

---

**Doküman sürümü**: 1.0  
**Son güncelleme**: Spec'in oluşturulduğu tarih  
**Hazırlayan**: Selman (proje sahibi) + Claude (matematik/mimari yardımcısı)
