# Recep Kaan Karaman: Planlama, Kontrol, Öğrenme

Branch: `feature/planning-control-rl` · Paketler: `uavlm.planning`, `uavlm.selection`, `uavlm.control`, `uavlm.learning`
Hocadaki modüller: M09–M14, M21 (+ opsiyonel M07/M08)

## Ne yapıyorsun?
Sıradaki alt hedefe uçağın gerçekten uçabileceği rotalar üretiyor, değerlendiriyor, en güvenlisini seçiyor ve NMPC ile takip ediyorsun.

| Slot | Görev |
|---|---|
| CandidateGenerator | 3B Dubins (CSC/CCC + irtifa için helis), kinodinamik arama (RRT* / hybrid A*), kısıtlı optimizasyon (CasADi). Her adayın `generator` alanını doldur |
| CandidateEvaluator | Fizibilite: hız, yatış (`R_min = V²/(g·tan φmax)`), tırmanma/alçalma. İlk ihlal edilen kısıt. Puanlar: risk, enerji, gözlem kalitesi, takip eforu |
| Selector | Önce kural tabanlı. Sonra supervised ön eğitim → Recurrent PPO + CVaR (`uavlm.learning`) |
| ReferenceSupervisor | Seçilen rotaya sınırlı düzeltme (hız, yanal, irtifa), sonra tüm ufukta yeniden fizibilite kontrolü |
| Controller | NMPC (CasADi/acados), önce indirgenmiş modelle. `valid_until` doğru doldurulur |

## Girdilerin
- `VehicleState` ← Dilara (EKF) · `PlatformLimits` ← Dilara (`configs/platform.yaml`)
- `SubGoal` ← Dilara (MissionTracker), içeriği Berra'nın `SemanticPlan`'inden
- `GroundingResult` ← Berra (risk puanına girer: desteklenmeyen iddia = daha yüksek risk)

## Çıktıların
- `ControlSequence` → Dilara (CommandGate)
- `CandidateSet`, `EvaluationSet`, `Selection`, `Reference`, `Header.parent_ids` ile karar izine → Berra (XAI), Dilara (metrik)

## İş birliği
- NMPC'nin uçak modeli ve RL ortamı (gözlem, ödül, reset): Dilara ile.
- RL ödülüne iddia durumlarının nasıl gireceği: Berra ile.
- Görev ekranı rotaları ve "neden bu rota" açıklamasını senin `Selection.reason`, `scores` ve `first_violation` alanlarından gösterir. Bunları okunur yaz (ör. `yasak bölge (kule) @t=+21.5 s`).
- Yükün en ağır olan sensin: sistem önce kural tabanlı seçiciyle çalışsın, RL sonra eklensin.

## Bitti listesi
- [ ] 3B Dubins + kinodinamik arama + optimizasyon aday üretiyor
- [ ] Fizibilite filtresi ilk ihlal edilen kısıtı yazıyor
- [ ] Kural tabanlı ve CVaR-PPO seçici çalışıyor
- [ ] NMPC sınırlara uyarak takip ediyor
- [ ] S3 (NMPC vs L1/PID vs kinematik MPC), S4, S5 sonuçları + rapor bölümü
- [ ] (Opsiyonel) S8: flow matching / diffusion adayları
