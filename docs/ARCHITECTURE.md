# Mimari

Modül numaraları (M00–M23) hocanın referans mimarisindeki numaralardır. Raporda aynı numaraları kullanıyoruz.

## Modüller ve sahipler

| # | Modül (slot) | Hocadaki karşılığı | Sahibi | Paket |
|---|---|---|---|---|
| 1 | Simulator | M00/M01 + 6DOF plant | Dilara | `uavlm.sim` |
| 2 | StateEstimator (EKF) | M02 (kestirim) + M23 | Dilara | `uavlm.estimation` |
| 3 | CoverageProjector | M02 (görsel) | Berra | `uavlm.perception` |
| 4 | SceneInterpreter (Qwen 3.5 + CoT) | M03–M05 | Berra | `uavlm.language` |
| 5 | ClaimGrounder | M06 | Berra | `uavlm.grounding` |
| 6 | MissionTracker | runtime | Dilara | `uavlm.runtime` |
| 7 | CandidateGenerator | M09 (+M07/M08 opsiyonel) | Recep | `uavlm.planning` |
| 8 | CandidateEvaluator | M10 | Recep | `uavlm.planning` |
| 9 | Selector (kural → CVaR-PPO) | M11 | Recep | `uavlm.selection` |
| 10 | ReferenceSupervisor | M12 + M13 | Recep | `uavlm.planning` |
| 11 | Controller (NMPC) | M14 | Recep | `uavlm.control` |
| 12 | CommandGate | M22 + M15 | Dilara | `uavlm.runtime` |
| – | Ana döngü / zamanlama | M16 | Dilara | `uavlm.runtime` |
| – | Karar izi analizi, karşı-olgusal | M17, M18 | Berra | `uavlm.xai` |
| – | Eğitim (supervised, CVaR-PPO) | M21 | Recep | `uavlm.learning` |
| – | Deney koşucusu, baseline, metrikler | M19, M20 | Dilara | `uavlm.eval` |
| – | Görev ekranı (UI), salt okunur | – | Berra | `ui/` (bkz. `docs/UI.md`) |

## Veri akışı (bir kontrol adımı)

```
Simulator ──SensorFrame──► StateEstimator ──VehicleState──► (herkes)
   ▲                                             │ + CameraFrame
   │                                             ▼
   │                 CoverageProjector ──CoverageEvidence──┐
   │                 SceneInterpreter  ──SemanticPlan──────┤
   │                                                       ▼
   │                                ClaimGrounder ──GroundingResult──┐
   │                 MissionTracker ──SubGoal────────────────────────┤
   │                                                                 ▼
   │   CandidateGenerator ──CandidateSet──► CandidateEvaluator ──EvaluationSet──► Selector
   │        ──Selection──► ReferenceSupervisor ──Reference──► Controller (NMPC)
   │                                                               │ ControlSequence
   └────────AuthorizedCommand──── CommandGate ◄────────────────────┘
```

## Üç hız
- **Yavaş (~1 s):** CoverageProjector → SceneInterpreter → ClaimGrounder. VLM yavaş, seyrek çağrılır.
- **Orta (~1 s):** Generator → Evaluator → Selector → Supervisor. Alt hedef değişince ya da referans reddedilince hemen çalışır.
- **Hızlı (~0.1 s):** Estimator → Controller → CommandGate → Simulator. VLM'i beklemez.

## Aşamalar

| Aşama | Recep | Berra | Dilara | Bitti sayılır |
|---|---|---|---|---|
| 0 Hazırlık | okuma, arayüz onayı | Qwen 3.5 kurulumu, ilk prompt | simülatör seçimi/kurulumu | `src/uavlm/interfaces/` main'de |
| 1 Uçan iskelet | 3B Dubins + kural tabanlı seçici | görev → alt hedef (çevrim dışı) | uçan uçak, EKF, baseline B0 | elle verilen noktalardan ihlalsiz uçuş |
| 2 Planlama + NMPC | kinodinamik arama, optimizasyon, fizibilite, NMPC | kamera → yer kapsamı | rüzgâr/gecikme/belirsizlik, CommandGate | çoklu aday + NMPC, bozucular altında |
| 3 Dil & görü | VLM alt hedeflerini planlamaya bağlama | 5 durumlu doğrulama, karar izi | ana döngü + MissionTracker, ilk metrikler | doğal dil görevle uçtan uca uçuş |
| 4 Öğrenme | supervised → CVaR-PPO | VLM çağrı profilleri | RL ortamı desteği, deney koşucusu | öğrenilmiş seçici karşılaştırılabilir |
| 5 Deney & XAI | S3, S4, S5 | S1, S2, S6, S7 | deney matrisi, grafikler | tablolar hazır |
| 6 Rapor | kendi bölümü | kendi bölümü | kendi bölümü + birleştirme | rapor + demo |

## Araştırma soruları

| # | Soru | Sahibi | Öncelik |
|---|---|---|---|
| S1 | Dil/görü bilgisi görev başarısını artırıyor mu? (VLM'siz B1 ile tam sistem) | Berra | Zorunlu |
| S2 | İddia doğrulama yanlış VLM iddialarının zararını sınırlıyor mu? (B2 ile B3) | Berra | Zorunlu |
| S3 | NMPC rüzgâr/gecikmede L1/PID ve kinematik MPC'den iyi mi? | Recep | Zorunlu |
| S4 | Öğrenilmiş seçici kural tabanlıdan iyi mi? (aynı aday havuzu) | Recep | Önemli |
| S5 | CVaR en kötü durumları azaltıyor mu? | Recep | Önemli |
| S6 | Asenkron/küçük VLM: hız ve doğruluk dengesi | Berra | Önemli |
| S7 | Açıklamalar kararın gerçek nedenini gösteriyor mu? (karşı-olgusal) | Berra | Zorunlu |
| S8 | Klasik ve üretken (flow/diffusion) adaylar birbirini tamamlıyor mu? | Recep | Opsiyonel |

Baseline'lar: B0 (waypoint + L1/PID), B1 (VLM'siz planlayıcı + NMPC), B2 (VLM, doğrulama yok), B3 (VLM + doğrulama + kural tabanlı seçici), OURS.
Metrikler: görev başarısı, sınır uyumu, takip hatası, enerji, hesaplama gecikmesi, XAI. Deneyleri Dilara koşar.
Her koşulda birden çok seed kullanılır. Ortalamanın yanında CVaR raporlanır ve her karşılaştırmada tek faktör değiştirilir.
