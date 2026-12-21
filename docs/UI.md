# Görev ekranı (UI)

Sahibi: **Berra** · Klasör: `ui/` · Teknoloji: **React 19 + TypeScript + Vite** (canlı veri için ileride FastAPI + WebSocket) · Durum: **sahte veriyle çalışıyor**

Kullanıcı görevi düz yazıyla verir, uçağın ne yaptığını, neye karar verdiğini ve neden verdiğini canlı izler.
Hem demo videosu hem XAI bölümü bu ekranla anlatılacak.

## Nasıl açılır?
Node.js 20+ gerekir.
```bash
cd ui
npm install
npm run dev        # http://localhost:5173
npm run build      # tip kontrolü + üretim derlemesi
```
İçinde küçük bir **sahte simülasyon** var (VLM, doğrulama, aday rotalar, uçuş taklit ediliyor). Görev ~2,5 dakikada biter.
Test kısayolları (adres sonuna eklenir): `#ff=60` 60 s ileri sarar, `#cloud` bulut açar, `#wrong` yanlış iddia ekler, `#nogrounding` doğrulamayı kapatır, `#tab=vlm` / `#tab=log` sekme seçer.

## Kod düzeni
```
ui/src/
├─ types/interfaces.ts   src/uavlm/interfaces/messages.py'nin TypeScript karşılığı (alan adları birebir, snake_case)
├─ data/view.ts          ViewFrame: ekranın bir anda çizdiği her şey. Bileşenler sadece bunu okur
├─ data/world.ts         demo harita + durum renkleri/metinleri
├─ data/mockSim.ts       sahte simülasyon (ViewFrame üretir). Gerçek veri gelince yerini replay/WebSocket kaynağı alır
├─ components/           TopBar (görev + test koşulları), MapView (SVG), CameraView (canvas),
│                        SidePanels (Görev adımları, Şu an, Gördükleri), DetailTabs, Stats
└─ App.tsx               durum, animasyon döngüsü, geri sarma
```
Kural: `messages.py` değişirse `types/interfaces.ts` aynı `interface/*` PR'ında güncellenir.

## Ekranda ne var, verisi nereden gelecek?
Ekran sadece `src/uavlm/interfaces/` mesajlarını okur. Yeni bir veri tipi icat etmez.

| Panel | Gösterdiği | Kaynak mesaj | Üreten |
|---|---|---|---|
| Üst çubuk: görev | Görev metni | `MissionCommand.text` | Kullanıcı / senaryo |
| Test koşulları | Rüzgâr, gecikme, bulut, yanlış iddia, doğrulama aç/kapa | `Scenario` (`wind_ned`, `sensor_delay_s`, …) + baseline seçimi | Dilara |
| Harita: uçak, uçulan yol | Konum, yön | `VehicleState.position_ned`, `attitude_rpy` | Dilara |
| Harita: yerler, yasak bölge | Depo, köprü, iniş bölgesi, kule | `WorldMap.objects` | Dilara |
| Harita: rotalar | Seçilen (lacivert), diğerleri (gri), elenen (kesik kırmızı) | `CandidateSet`, `EvaluationSet.feasible/first_violation`, `Selection.selected_traj_id` | Recep |
| Harita: kamera alanı, "modelin tahmini" | Görülen alan, iddia bölgesi | `CoverageEvidence.footprint_ne`, `Claim.region_*` | Berra |
| Kamera | Görüntü + tespit kutuları + durum etiketi | `CameraFrame.image`, `CoverageEvidence.visible_object_ids`, `GroundingResult` | Dilara + Berra |
| Görev adımları | Alt hedefler, aktif olan, ilerleme | `SemanticPlan.subgoals` + MissionTracker'ın aktif `goal_id`'si | Berra + Dilara |
| Şu an | Ne yapıyor, neden bu rota, kaç seçenek neden elendi, karşı-olgusal not | `Selection.reason/scores`, `EvaluationSet`, `uavlm.xai` karşı-olgusal sonucu | Recep + Berra |
| Gördükleri | Modelin iddiaları ve doğrulama durumu | `SemanticPlan.claims` + `GroundingResult.claims` (`status`, `calibrated_confidence`, `reason`) | Berra |
| Göstergeler | Hız, irtifa, yatış, enerji, kontrol modu | `VehicleState`, `AuthorizedCommand.mode`, enerji metriği | Dilara |
| Sekme: Rota seçenekleri | Aday tablosu + karar izi | `EvaluationSet`, `Header.parent_ids` zinciri | Recep + Berra |
| Sekme: Model çıktısı | VLM'in yapılandırılmış çıktısı | `SemanticPlan` (JSON) | Berra |
| Sekme: Kayıt | Olaylar (durum değişimi, elenen aday, fallback) | Karar izi kaydı | Dilara |
| Geri sar | Uçuşu geri sarıp herhangi bir anı inceleme | Kayıt dosyası (aşağıda) | Dilara |

Sahte simülasyondaki "gözlem süresi" ve "ilerleme" gerçek veride `EvaluationSet.observation_quality` ile gelir.

## Gerçek veriye bağlama planı
1. **Kayıttan oynatma (Aşama 2 sonrası):** Ana döngü (Dilara, `uavlm.runtime`) her adımda üretilen mesajları
   `runs/<run_id>/trace.jsonl` dosyasına yazar. Satır başına bir mesaj:
   `{"type": "VehicleState", "msg": <dataclasses.asdict(...)>}`. Ekran bu dosyayı açıp oynatır.
   Bu kayıt zaten deney metrikleri ve XAI için gerekiyor, ekran ayrıca bir şey istemiyor.
   Format ilk kullanıldığında `interface/trace-log` branch'inde `docs/INTERFACES.md`'ye eklenir (3 onay).
   Ekranda yeni bir `data/replaySource.ts` bu satırları `ViewFrame`'e çevirir; bileşenler değişmez.
2. **Canlı (Aşama 4–5):** FastAPI + WebSocket aynı JSON satırlarını canlı yayınlar (`data/wsSource.ts`, Python tarafı `requirements/server.txt`).
   Test koşulları paneli senaryo parametrelerini değiştirip yeni koşu başlatır.
3. Sahte simülasyon kodu kaldırılır. Ekranın görünümü değişmez.

## Kurallar
- Ekran **salt okunur**. Uçağa hiçbir zaman komut göndermez, komutu sadece `CommandGate` yazar.
- `ground_truth` gösterilecekse ayrı ve "gerçek değer (değerlendirme)" diye etiketlenir.
- Tasarım dili: açık zemin, tek vurgu rengi (lacivert `#284b7a`), durum renkleri soluk. Metinler düz Türkçe, teknik ayrıntı sekmelerde.
