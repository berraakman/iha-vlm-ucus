# Berra Akman: VLM, İddia Doğrulama, XAI

Branch: `feature/vlm-grounding-xai` · Paketler: `uavlm.perception`, `uavlm.language`, `uavlm.grounding`, `uavlm.xai` · Promptlar: `configs/prompts/`
Hocadaki modüller: M02 (görsel), M03–M06, M16 (VLM profilleri), M17–M18

## Ne yapıyorsun?
Doğal dil görevini ve kamera görüntüsünü anlayıp alt hedeflere ve kontrol edilebilir iddialara dönüştürüyorsun. Bu iddiaları fiziksel kanıtla doğruluyorsun. Kararların neden alındığını açıklıyorsun.

| Slot / iş | Görev |
|---|---|
| SceneInterpreter | **Qwen 3.5, frozen** (ince ayar yok). Prompt + JSON şeması: görev aşaması, alt hedefler, iddialar, belirsizlikler. Şemaya uymayan çıktı reddedilir. Goal id'ler sabit |
| CoverageProjector | Kamera görüntüsünü yere izdüşür: görülen alan poligonu, görünen nesneler, görünür oran |
| ClaimGrounder | 5 durum: SUPPORTED / CONTRADICTED / UNKNOWN / CONFLICT / STALE. Kanıt yaşı, kalibre güven, gerekçe |
| VLM profilleri | P0 senkron, P1 asenkron, P3 koşullu çağrı (P2 öğrenci opsiyonel). Gecikme/doğruluk ölçümü |
| Görev ekranı (`ui/`) | React + TypeScript + Vite ile hazır, sahte veriyle çalışıyor. Önce kayıttan oynatma (`trace.jsonl`), sonra FastAPI + WebSocket ile canlı. Ayrıntı: `docs/UI.md` |
| XAI (`uavlm.xai`) | `parent_ids` zinciriyle karar izi. Karşı-olgusal: tek iddiayı kaldır, karar değişiyor mu? |

## Girdilerin
- `MissionCommand`, `WorldMap` ← senaryo (Dilara; görev metinlerini sen yazarsın)
- `CameraFrame`, `VehicleState` ← Dilara
- Karar izi (adaylar, skorlar, seçim) ← Recep

## Çıktıların
- `SemanticPlan` (alt hedefler + iddialar) → Dilara (MissionTracker) ve Recep
- `GroundingResult` → Recep (evaluator, selector)
- XAI analizleri ve tabloları → rapor

## İş birliği
- Kamera pozu ve kalibrasyon formatı: Dilara ile. RL ödülünde iddia durumları: Recep ile.
- İlk iş Qwen 3.5'in gecikmesini ölçmek. GPU yetmezse küçük model + asenkron çağrı.

## Bitti listesi
- [ ] Qwen 3.5 görevden şemaya uygun alt hedef + iddia üretiyor
- [ ] Kamera kapsamı hesaplanıyor
- [ ] 5 durumlu doğrulama gerekçesiyle çalışıyor
- [ ] Karar izi + karşı-olgusal analiz çalışıyor
- [ ] Görev ekranı gerçek veriyle çalışıyor (kayıttan oynatma + canlı)
- [ ] S1, S2, S6, S7 sonuçları + rapor bölümü
