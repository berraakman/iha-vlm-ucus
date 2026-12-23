# Teknik Uygulama ve Deney Raporu: Planlama, Seçim, NMPC ve Öğrenme (Recep Kaan Karaman)

- **Kapsam:** Modüller M08–M14, M21 (`uavlm.planning`, `uavlm.selection`, `uavlm.control`, `uavlm.learning`) + araştırma soruları **S3, S4, S5** ve opsiyonel **S8**.
- **Test Doğrulaması:** `pytest tests -q` → **177 passed, 0 failed, 0 skipped**.
- **Deney Verileri:** Toplam **730 çoklu-seed 6DOF uçuşu** (`S3`: 240, `S4/S5`: 400, `S8`: 90). Ham CSV/JSON çıktıları `runs/exp_planning_s3_s4_s5_s8/` altında, eğitilmiş ağırlıklar `.gitignore` kapsamındaki `runs/models/` altında yeniden üretilebilir (`scripts/train_planning_models.py` ve `scripts/run_planning_experiments.py`).

---

## 1. Bitti Listesi ([docs/roles/recep.md](../roles/recep.md))

- [x] **3B Dubins (CSC/CCC + irtifa helisi) + kinodinamik arama (Hybrid A\*) + kısıtlı optimizasyon (CasADi/IPOPT)** aday üretiyor
- [x] **Fizibilite filtresi (`FeasibilityRiskEvaluator`)** ilk ihlal edilen kısıtı Türkçe ve zaman damgalı yazıyor (ör. `yasak bölge (kule) @t=+29.3 s`), **referans süpervizörü (`BoundedReferenceSupervisor`)** sınırlı düzeltme sonrası tam ufukta yeniden doğruluyor
- [x] **Kural tabanlı seçici** + **Supervised ön eğitim → Recurrent PPO & CVaR-PPO seçici** çalışıyor
- [x] **CasADi dinamik NMPC + Kinematik MPC** uçuş zarfı ve yasak bölge sınırlarına uyarak takip ediyor
- [x] **S3, S4, S5** çoklu-seed deney sonuçları + rapor bölümü tamamlandı
- [x] **(Opsiyonel) S8:** Conditional Flow Matching (OT-CFM) üretici aday üreteci geliştirildi, eğitildi ve klasik üreteçlerle tamamlayıcılık deneyi yapıldı

---

## 2. Mimari ve Modüller

| Paket / Dosya | Rol | Özet |
|---|---|---|
| `src/uavlm/planning/dubins3d.py` | M09 Analitik Üreteç | 6 kelimeli 2B Dubins (`LSL/RSR/LSR/RSL/RLR/LRL`), dikey değişimde **irtifa helisi**, yasak bölge sol/sağ kaçınma, CW/CCW gözlem yörüngeleri, eko hız varyantı |
| `src/uavlm/planning/kinodynamic.py` | M09 Kinodinamik Arama | Sabit kanatlı hareket primitifleriyle **Hybrid A\***, sert yasak bölge tamponu, analitik Dubins kapanış atışı |
| `src/uavlm/planning/optimizer.py` | M09 Optimizasyon | CasADi/IPOPT doğrudan kolokasyon NLP: hız, yatış, tırmanma/alçalma, minimum irtifa ve kuadratik yasak bölge mesafe kısıtları |
| `src/uavlm/planning/flow_matching.py` | M08 / S8 Üretici Model | 12 kontrol noktalı yerel koordinatlı **Optimal-Transport Conditional Flow Matching (OT-CFM)**; 8 RK2 ODE adımıyla ~2 ms'de çok-modlu aday üretimi |
| `src/uavlm/planning/evaluator.py` | M10 Fizibilite & Risk | Sürekli segment-çember yasak bölge kontrolü, hız/irtifa/tırmanma/yatış (`R_min`) denetimi, okunur `first_violation`, konumsal `GroundingResult` riski, enerji ve gözlem puanı |
| `src/uavlm/planning/supervisor.py` | M12–M13 Süpervizör | Sınırlı yanal/irtifa yumuşatma + hız/irtifa kırpma + tam ufukta yeniden fizibilite doğrulaması |
| `src/uavlm/selection/rule_based.py` & `learned.py` | M11 Seçici | İddia şüphesine uyarlanan + zaman-duyarlı histerezisli kural tabanlı seçici; dağılım logitleri üzerinde **sert fizibilite maskeli** öğrenilmiş seçici |
| `src/uavlm/control/nmpc.py` & `kinematic_mpc.py` | M14 / S3 Kontrolcü | Önceden derlenmiş parametrik CasADi/IPOPT **Dinamik NMPC** (EKF rüzgârı, yer izi vektör hizalama, yatış sürükleme + itki kuplajı, ~2.2 ms p95) ve **Kinematik MPC** |
| `src/uavlm/learning/env.py` & `cvar_ppo.py` | S4/S5 Öğrenme | `UavSelectionEnv(gymnasium.Env)`, alan rastgeleleştirmesi, `RecurrentPPO` aktöründe doğrudan behavioral cloning ön eğitimi ve Rockafellar–Uryasev `CvarRewardWrapper` |
| `src/uavlm/planning/methods.py` | Yöntem Kayıtları | `B1`, `OURS`, `OURS-rule-l1`, `OURS-kmpc`, `OURS-nmpc`, `OURS-supervised`, `OURS-ppo`, `OURS-cvar-ppo`, `OURS-cvar-ppo-nmpc`, `OURS-s8-fm`, `OURS-fm-only` |

---

## 3. Model Eğitim Özeti (`scripts/train_planning_models.py`)

Üç resmi senaryo (`depo_gozlem`, `alan_tarama`, `waypoints_manual`) üzerinde rüzgâr (0–10 m/s), hamle (0–1.5 m/s), sensör gecikmesi (0–0.2 s) ve kütle/sürükleme belirsizliği (`0.85–1.25`) ile toplam **3 dk 36 s** (CPU):

| Model | Eğitim Yöntemi | Örnek / Adım | Son Kayıp / Doğruluk | Süre | Ağırlık Dosyası |
|---|---|---:|---:|---:|---|
| **Supervised MLP** (`OURS-supervised`) | Uzman `RuleBasedSelector` taklidi (24 epizot, 60 epoch) | 3.976 karar | Loss `0.3886` / Acc **`%81.5`** | 22.5 s | `runs/models/selector_supervised.pt` (114 KB) |
| **Standart RecurrentPPO** (`OURS-ppo`) | 18 epoch BC ön eğitim → `MlpLstmPolicy` (`cvar_weight=0.0`) | 8.192 RL adımı | — | 84.0 s | `runs/models/selector_ppo.zip` (8.5 MB) |
| **CVaR-RecurrentPPO** (`OURS-cvar-ppo`) | 18 epoch BC ön eğitim → `MlpLstmPolicy` (`α=0.1, w=0.8`) | 8.192 RL adımı | — | 83.9 s | `runs/models/selector_cvar_ppo.zip` (8.5 MB) |
| **S8 Flow Matching** (`OURS-s8-fm`) | OT-CFM 120 epoch (15 rastgele uçuştan fizibl klasik yörüngeler) | 9.427 yörünge | MSE `0.09501` | 25.1 s | `runs/models/flow_matching.pt` (176 KB) |

---

## 4. Deney Sonuçları (`scripts/run_planning_experiments.py`)

### 4.1 S3 — NMPC vs Kinematik MPC vs L1/PID vs B0 (240 uçuş, $n=60$/yöntem)

| Yöntem | $n$ | Başarı (Ort / CVaR) | Yasak Bölge [s] (Ort / CVaR) | Zarf İhlali [s] (Ort / CVaR) | Takip RMS [m] (Ort / CVaR) | Enerji [Wh] (Ort / CVaR) | Hızlı p95 [ms] | Orta p95 [ms] | Süre [s] (Ort / CVaR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` | 60 | 1.00 / 1.00 | **3.57 / 11.52** | 0.00 / 0.00 | 5.16 / 7.28 | 10.21 / 12.29 | 0.15 | 0.10 | 120.8 / 134.2 |
| `OURS-rule-l1` | 60 | 1.00 / 1.00 | **0.00 / 0.00** | 0.087 / 0.867 | 1.33 / 1.93 | 14.62 / 22.53 | 0.22 | 78.38 | 188.5 / 260.7 |
| `OURS-kmpc` | 60 | 1.00 / 1.00 | **0.00 / 0.00** | **0.012 / 0.117** | 1.39 / **1.78** | **13.66 / 18.68** | 1.91 | 83.55 | **168.9 / 221.8** |
| `OURS-nmpc` | 60 | 1.00 / 1.00 | **0.00 / 0.00** | 0.033 / 0.333 | **1.28** / 1.84 | 13.77 / 20.95 | **2.24** | **72.75** | 169.5 / 228.7 |

- Planlama + fizibilite hattı `B0`'daki `3.57 s` (`wind_mps=8`'de `11.70 s`) yasak bölge ihlalini **tüm 180 uçuşta `0.00 s`**'ye indirdi ve takip RMS'ini **4× düşürdü** (`5.16 → 1.28 m`).
- `OURS-nmpc`, L1/PID'ye göre **~19 s daha kısa görev süresi**, **~%6 daha düşük enerji**, **2.6× daha düşük kuyruk zarf ihlali (CVaR)** ve `0.000` fallback oranı sağladı (hızlı döngü p95 = **`2.24 ms`**).

### 4.2 S4 & S5 — Öğrenilmiş Seçici ve CVaR-PPO Kuyruk Riski (400 uçuş, $n=100$/yöntem, 10 seed)

| Yöntem | $n$ | Başarı (Ort / **CVaR-10%**) | İlerleme (Ort / **CVaR-10%**) | Zarf İhlali [s] (Ort / **CVaR-10%**) | Yasak Bölge [s] | Takip RMS [m] (Ort / **CVaR-10%**) | Enerji [Wh] (Ort / **CVaR-10%**) | Süre [s] (Ort / **CVaR-10%**) | Orta p95 [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OURS-rule-l1` | 100 | 1.00 / 1.00 | 1.000 / 1.000 | 0.125 / 1.23 | 0.00 | 1.34 / 1.91 | 14.67 / 22.81 | 189.4 / 258.8 | 76.69 |
| `OURS-supervised` | 100 | 1.00 / 1.00 | 1.000 / 1.000 | 0.113 / 1.11 | 0.00 | 1.28 / 1.89 | 14.45 / 22.42 | 186.6 / 252.7 | 3.81 |
| `OURS-ppo` (standart) | 100 | 0.99 / **0.90** | 0.996 / **0.960** | **0.081 / 0.80** | 0.00 | **1.26** / 1.89 | **14.05** / 21.73 | **182.9** / 244.5 | 3.93 |
| `OURS-cvar-ppo` | 100 | **1.00 / 1.00** | **1.000 / 1.000** | 0.094 / 0.94 | 0.00 | 1.27 / **1.87** | 14.14 / **21.27** | 184.1 / **240.1** | **3.93** |

- **S4:** Öğrenilmiş seçiciler kural tabanlı seçiciyi hem ortalama hem CVaR-%10 takip hatası, enerji, zarf ihlali ve görev süresinde geçti.
- **S5:** Standart `OURS-ppo` `alan_tarama` + `gust_std_mps=2.0` koşulunda zaman aşımına düşerken (`success CVaR = 0.00`, `energy CVaR = 25.87 Wh`), **`OURS-cvar-ppo`** `%100` başarıyı korudu ve tüm kuyruk metriklerinde (`success`, `tracking RMS`, `energy`, `mission_time` CVaR-%10) standart PPO'yu geride bıraktı.

### 4.3 S8 (Opsiyonel) — Conditional Flow Matching vs Klasik Üreteçler (90 uçuş, $n=30$/yöntem)

| Yöntem | $n$ | Başarı | Yasak Bölge [s] | Zarf İhlali [s] (Ort / CVaR) | Takip RMS [m] (Ort / CVaR) | Fallback Oranı | Orta p95 [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OURS-fm-only` | 30 | 0.00 | **0.00** | 0.003 / 0.033 | 4.77 / 5.49 | **0.514** | 1.91 |
| `OURS-nmpc` (Dubins + Hybrid A\* + IPOPT) | 30 | **1.00** | **0.00** | 0.067 / 0.667 | 1.42 / 1.89 | 0.000 | 88.75 |
| `OURS-s8-fm` (Dubins + Hybrid A\* + FM) | 30 | **1.00** | **0.00** | **0.063 / 0.533** | **1.40 / 1.79** | 0.000 | **4.99** |

**Üreteç Bazlı Tamamlayıcılık:** `dubins3d` %96.0–96.6 fizibilite / %64.9 seçim payı; `hybrid_astar` %100.0 fizibilite / %33.9–35.0 seçim payı; `opt` (IPOPT) %47.0 fizibilite / %1.22 seçim payı; `flow_matching` (OT-CFM) %12.5 fizibilite / %0.17 seçim payı (`OURS-fm-only` %3.72). Sinirsel üretici tek başına eğrilik kısıtlarını sık ihlal etse de M10+M22 katmanı `0.00 s` yasak bölge ve `0` kaza garantilemiş; klasik üreteçlerle birleştiğinde (`OURS-s8-fm`) IPOPT'a kıyasla orta döngü gecikmesini **18× azaltmıştır** (`88.75 → 4.99 ms`).

---

## 5. Yeniden Üretme

```bash
python scripts/train_planning_models.py          # ağırlıklar -> runs/models/ (~3.5 dk)
python scripts/run_planning_experiments.py       # 730 uçuş -> runs/exp_planning_s3_s4_s5_s8/
pytest tests -q                                  # 177 test
```
