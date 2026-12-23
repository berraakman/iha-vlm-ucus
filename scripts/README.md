# Simülasyon, kestirim ve deney betikleri (Dilara)

Kurulum: `pip install -r requirements/sim.txt` (repo kökünden). Çıktılar `runs/` altına yazılır, commit edilmez.

```bash
# Tek görev: trace.jsonl (görev ekranı için), truth.jsonl, metrics.json, flight.png
python scripts/run_mission.py --scenario configs/scenarios/depo_gozlem.yaml --method B0+fake-perception \
    --wind 8 --wind-from 60 --gust 1 --delay 0.1

# Deney matrisi: results.csv, summary.csv, summary.md (rapor tablosu), plots/
python scripts/run_experiments.py configs/scenarios/matrices/smoke.yaml      # haftalık entegrasyon, ~10 s
python scripts/run_experiments.py configs/scenarios/matrices/full.yaml       # 300 koşu, ~2 dk (8 çekirdek)

# Testler
pytest tests/sim_estimation_eval -q
```

## Ne nerede?
| Paket | İçerik |
|---|---|
| `uavlm.sim` | `FixedWingSimulator` (Aerosonde sınıfı 6DOF, RK4), iç döngü otopilot, rüzgâr + hamle, gürültülü/gecikmeli sensörler, nadir kamera, YAML yükleyiciler |
| `uavlm.estimation` | `WindEKF`: konum, hız, rüzgâr; gecikmeli ölçümü `now`'a ileri tahmin eder, `last_measurement_time` = çekim zamanı |
| `uavlm.runtime` | `MissionLoop` (üç hız), `MissionTracker`, `DeadlineCommandGate` (geç/başarısız çözümde loiter), `TraceWriter`, Berra'nın modülleri gelene kadar `fakes.py` |
| `uavlm.eval` | Baseline B0 (waypoint + L1/PID), yöntem kaydı, 6 metrik + CVaR, deney koşucusu, grafikler |

## Kendi modülünü bağlamak (Recep, Berra)
`uavlm.eval.methods.register_method` ile yöntem kaydedin; verilmeyen slotlar B0 / sahte modülle dolar:

```python
# src/uavlm/planning/methods.py (koşucu bu dosyayı varsa otomatik içe aktarır)
from uavlm.eval.methods import default_modules, register_method
register_method("B3", lambda platform, cfg: default_modules(platform, cfg, generator=..., evaluator=..., selector=...,
                                                            supervisor=..., controller=...))
```
Sonra matristeki `methods:` listesine ekleyin. Simülatör sadece `source == "M22"` olan `AuthorizedCommand` kabul eder.

## Açık konular
- Kamera montajı: gövdeye sabit, nadir; görüntü üstü = burun. `CameraFrame.attitude_rpy` = gövde açısı. Berra ile teyit edilecek.
- Simülatör: JSBSim / ArduPilot SITL tercihi hocaya soruluyor; şimdilik kendi 6DOF modelimiz (hızlı, deterministik, seed'li).
- `trace.jsonl` formatı `docs/UI.md`'deki gibi; `interface/trace-log` PR'ı ile INTERFACES.md'ye eklenecek.
