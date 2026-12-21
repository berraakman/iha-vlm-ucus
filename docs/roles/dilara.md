# Dilara Cömert: Simülasyon, Durum Kestirimi, Deney

Branch: `feature/sim-estimation-eval` · Paketler: `uavlm.sim`, `uavlm.estimation`, `uavlm.runtime`, `uavlm.eval` · `configs/platform.yaml`, `configs/scenarios/`, `scripts/`
Hocadaki modüller: M00–M02 (kestirim), M23, M22/M15, M16, M19–M20

## Ne yapıyorsun?
Herkesin üzerinde çalıştığı zemini kuruyorsun: uçağı uçuran simülatör, durum tahmini, modülleri birleştiren ana döngü ve deneyler. İlk haftalarda kritik yol sende: simülatör gecikirse herkes gecikir.

| Slot / iş | Görev |
|---|---|
| Simulator | 6DOF + aerodinamik (JSBSim veya ArduPilot SITL + Gazebo), kamera görüntüsü, iç döngü otopilot (roll/pitch/throttle setpoint'i takip eder). Rüzgâr + hamle, sensör gecikmesi, model belirsizliği (kütle ±20%, sürükleme ±30%) |
| `configs/platform.yaml` | Uçuş zarfı: V_min, V_max, V_cruise, max yatış, tırmanma/alçalma açıları, kütle, batarya, enerji modeli |
| StateEstimator | EKF: konum, hız, açılar, rüzgâr. Son ölçüm zamanı (kanıt yaşı) |
| CommandGate | Süre kontrolü, tek yazar. Geç/başarısız çözümde loiter |
| Ana döngü (`uavlm.runtime`) | MissionTracker, üç hızlı zamanlama, karar izi kaydı (`runs/<run_id>/trace.jsonl`, görev ekranı bunu oynatır, bkz. `docs/UI.md`), modül bazında süre ölçümü |
| Deney (`uavlm.eval`) | Baseline B0 (waypoint + L1/PID), yöntem × koşul × seed koşucusu, 6 metrik + CVaR, grafikler |

## Girdilerin
- `ControlSequence` ← Recep · `SemanticPlan` ← Berra (MissionTracker için) · görev metinleri ← Berra

## Çıktıların
- `SensorFrame`/`CameraFrame` → Berra · `VehicleState` → Berra, Recep · `PlatformLimits` → Recep
- `SubGoal` (MissionTracker) → Recep · `AuthorizedCommand` → simülatör
- Tüm deney tabloları ve grafikler → rapor

## İş birliği
- NMPC modeli ve RL ortamı: Recep ile. Kamera pozu/kalibrasyon formatı: Berra ile.
- `ground_truth()` sadece değerlendirmede kullanılır, hiçbir politika modülüne verilmez.

## Bitti listesi
- [ ] 6DOF simülatör + kamera + rüzgâr/gecikme/belirsizlik
- [ ] EKF durum ve rüzgâr tahmini
- [ ] Ana döngü, MissionTracker, CommandGate
- [ ] Baseline B0 + deney koşucusu + 6 metrik
- [ ] Tüm deney tabloları/grafikler + rapor bölümü (simülasyon, deney düzeni) + raporu birleştirme
