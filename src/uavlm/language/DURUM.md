# VLM hattı: durum ve devir notu (22–23 Aralık 2026)

Bu dosya, bu branch'te çalışacak bir sonraki kodlama asistanı ve Berra için yazıldı. Önce bunu oku,
sonra repo kökündeki kural dosyasını, `docs/roles/berra.md`, `docs/ARCHITECTURE.md` ve `docs/INTERFACES.md`'yi oku.

## 0. Çalışma şekli (Berra'nın kuralları, pazarlıksız)

- Cevaplar **Türkçe**; kod, tanımlayıcılar ve commit mesajları **İngilizce**.
- **VLM'in davranışını ilgilendiren her kararı Berra verir.** Bir bulgu çıkınca seçenekleri (prompt mu, kod mu,
  ne olsun) önerilen seçenek işaretli olarak sor, cevabı beklemeden uygulama. Kod içinde kararlar
  `Berra, <tarih> (<adım>)` yorumuyla işaretli; aynı şekilde devam et.
- Rutin işlerde (test düzeltme, ölçüm altyapısı) sorma, yap ve şu üç başlıkla raporla:
  **Ne değişti / Neden / Doğrulama**.
- **Push yalnızca Berra her seferinde açıkça isterse.** Commit'lerde yapay zekâ aracı adı, `Co-Authored-By`
  veya "Generated with" satırı **olmaz**. Force-push yok. `main`'e doğrudan push yok.
- Sadece kendi alanındaki dosyalara dokun (kural dosyasındaki tablo). Ortak dosya değişikliği `interface/<konu>` branch'inde.
- **Gizlilik:** Mimari, hocanın yayımlanmamış tez çalışmasına (τDRIVE) dayanıyor. Hocanın PDF'i, fotoğrafı, plan PDF'i ve
  rapor PDF'leri asla commit edilmez, dış servislere gönderilmez. Repo private.
- `data/` gitignored: bench sonuçları ve demo sayfası repoda yok, çalıştırılan makinede yeniden üretilir.

## 1. Proje (kısa)

Ders: Robot Tasarımı ve Uygulamaları. Doğal dil görevli **sabit kanatlı İHA**: görev metni + kamera görüntüsü →
dondurulmuş VLM → alt hedefler ve kontrol edilebilir iddialar → iddia doğrulama → rota adayları → risk-duyarlı seçim → NMPC → simülasyon.

| Kişi | Branch | İş |
|---|---|---|
| Recep Kaan Karaman | `feature/planning-control-rl` | 3B Dubins / kinodinamik arama, değerlendirme, seçim (kural → CVaR-PPO), NMPC |
| **Berra Akman** | `feature/vlm-grounding-xai` | **VLM (SceneInterpreter), CoverageProjector, ClaimGrounder, VLM çağrı profilleri, XAI, görev ekranı (`ui/`)** |
| Dilara Cömert | `feature/sim-estimation-eval` | Simülasyon, EKF, MissionTracker, CommandGate, senaryolar, değerlendirme |

Durum (23 Ara): VLM işi ile Dilara'nın simülasyonu (`feature/sim-estimation-eval` @ `ab55b09`) birleştirildi ve Berra'nın
isteğiyle `main`'e alındı. Recep'in planlama kodu 24 Aralık'ta `main`'e girdi. **Güncel durum Bölüm 1a'da**; sonraki bölümlerdeki eski
ölçümler tarihçe olarak duruyor.

## 0a. Zorunlu deneyler: sonuçlar (24 Aralık 2026) — EN GÜNCEL

Kod sürümü: `04dcb09` (`main`), bu sürümden sonra kod değişmedi. Deneyler `uavlm.xai.experiments` ile uçuldu, rapor
uçuş loglarından otomatik çıktı (`uv run python -m uavlm.xai.experiments report`). Model yerel Ollama'da `gemma4:12b`.

| # | Koşu | Uçuş | Durum |
|---|---|---|---|
| 1 | S2: yanlış iddia, B2 (doğrulama kapalı) / B3 (açık), seed 0–2 | 36 | Bitti |
| 2 | S1 VLM'siz kol (B1), 14 görev, seed 0–2 | 42 | Bitti |
| 3–4 | S1 VLM'li kol (`VLM-P3-V8-OURS`), 14 görev, seed 0–2 | 42 | Bitti (ekip arkadaşı uçtu, loglar birleştirildi) |

Toplam 120 uçuş, kullanılamayan uçuş yok. Tam loglar repoya konmaz (`runs/deneyler/`); 78 uçuşluk ara özet
`results/deneyler-2026-12-24/` altında. Makale düzeninde rapor PDF'i (özet, sistem, yöntem, bulgular, tartışma, sonuç)
yerelde tutuluyor, repoya konmuyor.

### Sınanan sorular nasıl sonuçlandı

**S1 — Dil/görü bilgisi görev başarısını artırıyor mu? EVET.**
- Görevini istendiği gibi bitiren uçuş: VLM'siz 9/42, VLM'li 42/42. 14 görevin 11'inde VLM daha iyi, 0'ında daha
  kötü, 3'ünde eşit (işaret testi p = 0,001). İki kolda planlayıcı/seçici/NMPC aynı; tek fark görev yorumlayıcısı.
- VLM'siz kolun bütün hataları plan aşamasında: eş anlamlı fiil ("fotoğrafla", "kontrol et" → gözlem yerine git),
  sıra ve dönüş adımını kaçırma, takma ad ("bina"), eksik hedef ve yasak bölgedeki kuleyi hedef alma.
- Süre/enerji ortalaması (tüm uçuşlar): B1 137,7 s / 11,3 Wh, VLM 75,6 s / 5,3 Wh. Farkın bir kısmı B1'in başarısız
  uçuşlarının 300 s sınırına kadar sürmesinden. İkisinin de başardığı tek adımlı "one2"de VLM daha yavaş
  (6 s'ye karşı 36 s): ilk model cevabını bekliyor. İki kolda da yasak bölgede 0 s.
- Model çağrıları: 167 kabul, 13 kullanılamaz, 42 uçuş bitince sonuçlanmamış (her uçuşta bir).

**S2 — Doğrulama yanlış iddianın zararını sınırlıyor mu? EVET (zarar azaldı).**
- İlk düzenekte (3 seed) doğrulama kapalıyken bile 0/15 uçuşta zarar vardı → SINANAMIYOR. Neden: kabul edilen
  "depo şurada" iddiası hedefe hiç girmiyordu (aday rotalar hep haritadaki depo etrafında); rota yanındaki hayali
  bina 91 m sapma yapıp yolu sadece %0,3 uzatıyordu; köprüdeki hayali binada hedefe ulaşma kaçınmadan ağır basıyordu.
- Yeni düzenek (`xai/injection.py`, `xai/experiments.py`, `xai/report.py`; **yalnız deney düzeneği, sistemde yok**):
  - Hedef kaydırma: doğrulamadan SUPPORTED geçen, harita nesnesi hakkındaki `visible` iddia, o nesneye giden
    goto/observe hedefini iddianın yerine taşır (harita eskiyse görüntü düzeltir). İki kolda aynı; tek fark doğrulama.
  - Yanlış depo konumu, uçak gerçek depoya 250 m yaklaşınca söylenir.
  - Başarı ayrıca uçağın gerçek yolunda gerçek deponun gözlenip gözlenmediğine göre kontrol edilir (gerçek değer
    yalnız değerlendirmede).
- Sonuç (10 seed, 120 uçuş): zarar gören uçuş B2 (kapalı) 10/50, B3 (açık) 0/50, Fisher p = 0,0012. Zararın tamamı
  "depo 250 m yanlış yerde"den: B2 10/10 (görev süresi %80, yol %87 uzuyor; görev yine tamamlanıyor), B3 0/10
  (CONTRADICTED), tek başına p ≈ 0,00001. Depo 106 m: B2 133 m sapma ama %5 altı; B3 CONFLICT.
  Tek karelik hayali bina: B2 98 m, B3 0 m (UNKNOWN).
- Zayıflık sürüyor: her karede tekrar eden hayali binayı B3 de kabul ediyor (`grounder.py` "≥2 ayrı karede aynı yerde
  → SUPPORTED"); bu deneyde zarar eşiğine ulaşmadı. Zarar görev kaybı değil gecikme; %5 eşiği değiştirilmedi.
- Yeniden üretmek (~10–15 dk, VLM gerekmez):
  `uv run python -m uavlm.xai.experiments fly --only S2 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 6 --out runs/s2-retarget-10`
  ardından `report --out runs/s2-retarget-10`.

**S7 — Açıklama kararın gerçek nedenini gösteriyor mu? KISMEN (%90,2).**
- 111 uçuşun 12.242 kararı logdan birebir yeniden üretildi (9 VLM'siz uçuşta plan yok, karar yok). Kararı değiştiren
  etkenlerin hepsi 11.041 kararın açıklamasında yazıyor.
- Açıklamada hiç yazmayan etkenler: "önceki rotada kalma" (968 karar) ve "manevra zorluğu" (201 karar).
- "Yasak bölge" gerekçesiyle elenen 11.666 adayın hepsinde gerekçe doğru (bölge kaldırılınca gerekçe düşüyor).

### Eksikler

1. **S2 hedef kaydırma sadece deney düzeneğinde** (karar: sisteme alınmadı). Sunumda böyle anlatılmalı. S2'nin zararı
   tek iddia türünden (depo 250 m) geliyor; S2 VLM'siz (anahtar kelimeli yorumlayıcı + enjekte iddia) koşuldu.
2. **Tekrar eden yalan**: haritayı bilmeyen "ikinci bakış" çağrısı doğrulamaya bağımsız kanıt olarak bağlanmalı
   (`grounding/grounder.py`, `language/second_look.py`: Berra). Bu S1'in VLM'li kolunu da değiştirir; S1-VLM (~40 dk
   GPU'lu bilgisayarda) ve VLM'li S2 (~20–25 dk) yeniden koşulmalı.
3. **S7**: "önceki rotada kalma" ve "manevra zorluğu" açıklama metnine eklenmeli (`selection/rule_based.py`: Recep).
   "Yatış sınırı" gerekçesiyle elenen 4.259 aday ayrıca sınanmadı.
4. **Karşılaştırma tabanı zayıf**: S1'deki B1 basit bir anahtar kelime eşleştiricisi (14 görevin 3'ünü çözüyor);
   görselsiz bir dil modeli tabanına karşı da ölçülmeli.
5. **Geçerlilik**: tek sentetik dünya, sentetik kamera, görev başına 3 seed. Gerçek hava görüntüsü, başka haritalar,
   daha çok seed yok.
6. **Recep'e bildirilecek**: `planning/evaluator.py` doğrulanmış `unknown_object` iddialarını engel sayıyor
   (`04dcb09` öncesi eklendi).
7. Hocaya sorulacak: Qwen yerine Gemma 4 12B kullanılması.

### Yeniden koşmak (gerekirse)
Biten uçuş tekrar uçulmaz; yeniden koşulacak grubun klasörlerini silin ya da `--out` ile yeni klasör verin.
```bash
uv run python -m uavlm.xai.experiments fly --only S1-B1 S2 --seeds 0 1 2 --workers 6
caffeinate -i uv run python -m uavlm.xai.experiments fly --only S1-VLM --seeds 0 1 2 --workers 1   # tek Ollama: workers 1
uv run python -m uavlm.xai.experiments report
```

## 1a. Birleşme sonrası güncel durum (23 Aralık 2026)

**VLM tarafı**
- `interpreter.py`: gözlem yarıçapı 150 m (40 ve 100 m'de uçak hedefte yeterince kalamıyordu), yer hedeflerine 100 m
  irtifa; adıma yalnız haritayla uyumlu `visible` iddialar bağlanır. Görevdeki bir hedef planda yoksa tekrar sorulur
  (kod adım eklemez); haritada olmayan hedefin notu görevdeki kelimeyi içerir; görev değişince durum sıfırlanır.
- `scene_v7`: v5 + kameranın gerçek yönünü anlatan satır. Simülatör yöntemleri v7, `InterpreterConfig` varsayılanı v5.
- `perception/coverage.py` (M02): ayak izi, görünmesi beklenen nesneler, açık görüş oranı. Bulut testi yalnız sentetik görüntüye uygun.
- `grounding/grounder.py` (M06): 5 durum, öncelik STALE > UNKNOWN > CONTRADICTED > CONFLICT > SUPPORTED; `calibration.py` ölçülmüş güven.
- `language/profiles.py` (M16): P0, P1, P3; gecikme simülasyon zamanına yansır, süresi geçen cevap reddedilir. P2 ve cascade yok.
- `xai/` : karar izi (M17), karşı-olgusal analiz (M18). Gerçek seçici gelene kadar `ClaimAwareSelector` yedeği.
- `language/methods.py`: `VLM-P0`, `VLM-P1`, `VLM-P3`, `VLM-P1-no-grounding`. Çalıştırma: `python scripts/run_mission.py --method VLM-P1`
  (`UAVLM_MODEL` okunur).

**Dilara'nın alanında yapılan değişiklikler (Dilara'nın gözden geçirmesi bekleniyor)**
- `mission_tracker.py`: bir planda eksik kalıp geri gelen hedef yeniden uçulur (önceden kalıcı atlanıyordu).
- `loop.py`: biten adımlar VLM'e bildirilir, durumlu modüller uçuş başında sıfırlanır, aynı plan ize bir kez yazılır,
  kamera karesi `SensorFrame`'e bağlanır.
- `simulator.py`: `CameraFrame` pozu gerçek değil ölçülen poz. `depo_gozlem.yaml`: depo takma adları. VLM yöntemleri 640×480 görüntü kullanır.

**Sunucu ölçümleri** (104 sahne, v5, düzeltmelerden önce)

| | Gemma 4 12B | Qwen 3.5 9B | Gemma 4 e4b |
|---|---|---|---|
| Plan doğru (104) | **103** | 93 | **103** |
| Aşama doğru (103) | **90** | 74 | 71 |
| Kutu IoU | **0,88** | 0,72 | 0,65 |
| Yanlış haritayı fark etme (36) | 20 | **25** | 19 |
| Gecikme p50 | 7,5 s | 11,9 s | **5,5 s** |

12B, düzeltmelerden sonra v5 → v7: plan 103 → 102, aşama 90 → 88, yanlış harita 20 → 20. Eğik kamera (16 görüntü): depo
v5'te 2, v7'de 12 karede görüldü. Güven (held-out, 44 iddia) Brier: model 0,106, doğrulama 0,030; CONTRADICTED, UNKNOWN ve
STALE değerleri ölçüm değil varsayım.

Gerçek 12B ile uçuş (`depo_gozlem`, birer koşu): P1 ve P3 görevi 102 s'de bitirdi; 15'e karşı 5 model çağrısı; bayat iddia %43'e karşı %73.

**24 Aralık güncellemesi (Recep'in planlama kodu `main`'e girdikten sonra)**
- Yeni yöntemler: `VLM-P1-OURS`, `VLM-P3-OURS` = VLM + Recep'in planlayıcısı ve NMPC'si (`OURS-nmpc`).
- Görev metni: "gidip", "kontrol edip", "varıp" tanınır; "araç" adı artık "arazi" ile karışmaz.
- Modelin `survey` adımı `observe` sayılır, böylece yasak bölge ve hedef kontrollerinden geçer. Yani "tara" şimdilik
  4 s'lik gözlemdir; anahtar kelimeli yorumlayıcı aynı görevde 30 s tarar. **Karar bekliyor (Berra).**
- Model adı tek yerde: `backends.DEFAULT_MODEL` (`gemma4:12b`, `UAVLM_MODEL` ile değişir). Model her zaman
  yerel Ollama'da (`127.0.0.1:11434`) çalışır; `OLLAMA_HOST` dikkate alınmaz.
- 104 sahne, v7: plan 103, aşama 88/103, yanlış harita 21/36. Eğik kamera: depo 13/16 karede görüldü (v5: 4/16).
- Gerçek 12B ile 6 uçuş (iki senaryo, B0 ve OURS, P1 ve P3; birer koşu): hepsi tamamlandı, yasak bölge 0 s. Uçuşlar son üç
  küçük düzeltmeden (mesafe sırası, eski kare, ad eşleme) önce yapıldı.
- Ekran kartsız bilgisayarda e4b'nin tek cevabı 116 s sürdü (zaman aşımı 120 s, profil sınırı 20 s): orada VLM'li uçuş
  sonuç vermez, yalnız `smoke` ve testler anlamlıdır.

**Testler:** `uv run pytest`: VLM 141, simülasyon 31, planlama 16; model gerektirmez.

**Eksikler (24 Aralık 2026, proje geneli)**

Sistem uçtan uca çalışıyor; eksik olan VLM tarafının karşılaştırma deneyleri ile rapor. Önerilen sıra: S2, S1, S7, S6, görev ekranı, rapor.

| Eksik | Sahibi | Durum |
|---|---|---|
| **S2** (zorunlu): doğrulama yanlış iddianın zararını azaltıyor mu? (B2 ile B3) | Berra | Bilerek yanlış iddia verme kodu yok, deney yapılmadı |
| **S1** (zorunlu): VLM görev başarısını artırıyor mu? (B1 ile tam sistem) | Berra | Karşılaştırma yapılmadı |
| **S7** (zorunlu): açıklama kararın gerçek nedenini gösteriyor mu? | Berra | `xai/counterfactual.py` var; koşucuya bağlı değil (`counterfactual_consistency` hep `None`), sonuç tablosu yok |
| **S6**: VLM hız/doğruluk dengesi | Berra | Model testleri var; P1 ve P3 uçuşları birer koşu, çok seed'li tablo yok. P2 (opsiyonel) ve cascade yok |
| Görev ekranı (`ui/`) | Berra | Sahte veriyle çalışıyor; `trace.jsonl` oynatma ve canlı bağlantı yok. `scripts/view.py` gerçek uçuşları oynatıyor |
| Genel deney matrisi (`full.yaml`) | Dilara | Yalnız B0 var; diğer yöntemler eklenip koşulacak |
| Rapor ve demo | Herkes | Yalnız Recep'in bölümü var (`docs/reports/planning_control_rl.md`) |

S3, S4, S5 ve S8, Recep'in raporuna göre tamam (730 uçuş); VLM tarafında yeniden koşulmadı.

Modelin ve kodun bilinen sınırları:
1. Yanlış harita 15/36 sahnede fark edilmiyor; yol üstündeki haritasız bina 0/4.
2. Model depoya bakarken aşamayı `observe` yazmıyor (eğik kamerada 0/16); görev takibi buna bağlı değil.
3. İddialarda ufuk (`horizon_s`) hep 0; `GroundedClaim` konum taşımıyor (arayüz değişikliği gerekir).
4. CONTRADICTED, UNKNOWN ve STALE güven değerleri ölçüm değil varsayım.

Karar bekleyenler:
- Hocaya: Qwen 3.5 yerine Gemma 4 12B; JSBSim/ArduPilot yerine kendi 6DOF uçuş modeli.
- Berra: "tara" 4 s gözlem mi kalsın, 30 s gerçek tarama mı olsun (öneri: 30 s).
- Dilara: kendi dosyalarındaki VLM kaynaklı değişiklikleri gözden geçirsin.

Mimari kuralları (VLM tarafını ilgilendirenler):
- Her çıktı `Header` taşır (`msg_id`, `source`, `stamp`, `parent_ids`).
- `ground_truth` sadece değerlendirmede kullanılır. `WorldMap` politika girdisidir; görünüş ve takma ad etiketleri önceden bilinen harita bilgisidir.
- VLM'in serbest metni kumandaya gitmez: sadece şemaya uyan, doğrulanmış çıktı plana girer. Komutu sadece `CommandGate` yazar.

## 2. Ne yapıldı (kod haritası)

`src/uavlm/language/`
- `interpreter.py`: `VlmSceneInterpreter` (M03–M05). Akış: prompt kur → backend → parse + şema →
  kod kuralları (aşağıda) → geçersizse hata mesajıyla **1 kez** tekrar sor → yine geçersizse son geçerli plan **stale** işaretli döner.
  Backend hatası/timeout'ta tekrar yok, doğrudan stale. Goal id'leri modeli değil kod verir (`(kind, target)` → sabit id).
  Geçerli cevaptan sonra **`_ground`** çalışır (aşağıda, C1). `CallRecord` her çağrının izini tutar (denemeler, hatalar,
  birleştirilen/düşürülen adımlar, düzeltilen aşama, silinen notlar, `dropped_claims`, `map_notes`, piksel kutular).
- `schema.py`: Pydantic şema (`phase`, `subgoals`, `claims`, `uncertainties`). Kutu **0–1000 normalize** koordinat;
  kod `norm1000_to_pixels` ile piksele çevirir.
- `prompt.py`: şablon doldurma (`configs/prompts/scene_v*.md`), harita satırları (yön + mesafe, görünüş ipucu, NO-FLY,
  takma adlar), Türkçe ad eşleme (`normalize_tr`, `mentioned`), görevdeki fiil (`mission_verb`).
- `backends.py`: `OllamaBackend` (temperature 0, timeout 120 s, `num_predict` 1024, her zaman yerel Ollama), `BackendError`.
- `bench.py`: sabit tohumlu sentetik test setleri ve otomatik puanlama (Bölüm 4).
- `demo.py`: 8 karelik uçuş → `data/demo/index.html`. `smoke.py`: tek sahne hızlı deneme.

`src/uavlm/grounding/projection.py` (**yeni, C1**): piksel ↔ düz zemin (NED). `attitude_rpy` radyan, ZYX
(`Rz(yaw)·Ry(pitch)·Rx(roll)`), kamera gövdeye sabit ve aşağı bakıyor. Korumalar: irtifa ≤ 0 → None, ufka 5°'den yakın ışın
→ None, 2000 m'den uzak → None, kamera arkası → None. İşaretler testli: +roll ayak izini sola (−E), +pitch ileri (+N) kaydırır.
`box_footprint` kutunun yer merkezi + yarıçapı (köşe ufuk üstündeyse yarıçap None → varsayılan 30 m), `compass_tr` 8 yön Türkçe.

`src/uavlm/perception/synthetic.py`: yukarıdan bakan sentetik sahne + kesin gerçek kutular. Kamera şimdilik **nadir ve düz**.
`demo_world()`: home (`helipad_h`), depot (`red_roof`, `alias:bina`, `alias:ambar`), bridge (`over_river`), tower (`no_fly`).

`configs/prompts/`: `scene_v1` … `scene_v6`. **Varsayılan v5.** v6 denendi ve elendi (Bölüm 4). Testler:
`tests/vlm_grounding_xai/` (güncel sayı Bölüm 1a'da).

### Kod kuralları (Berra'nın kararları, çağrı içindeki sıra)
1. `_drop_unplannable`: haritada olmayan veya görevde adı geçmeyen hedefe giden goto/observe adımı **silinir**, kod notu eklenir;
   modelin o adımla ilgili notu silinir. Kod notu görevdeki asıl kelimeyi içerir (eski gerileme düzeltildi).
2. `_check_ids`: iddiada bilinmeyen nesne → tekrar sor. NO-FLY nesneye goto/observe → tekrar sor. `return` sadece home'a.
3. `_check_verbs`: görev "gözlemle/incele…" diyorsa ve plan sadece goto yazdıysa → tekrar sor.
4. `_drop_completed`, 5. `_merge_redundant_goto`, 6. `_fix_return_phase`, 7. `_check_steps`, 8. `_filter_no_fly_notes` (değişmedi).
9. **`_ground` (yeni, 23 Ara, agy ile iki turda gözden geçirildi):** kutular bir kez yere izdüşürülür →
   - `Claim.region_center_ne` / `region_radius_m` doluyor (sadece visible + kutu varsa).
   - **Harita notu:** görev hedefi görünür ve haritadan `max(25 m, 1,5×yarıçap)` uzaktaysa "depo haritadaki yerinden 63 m
     kuzeybatıda görüldü."; harita hedefi görüntünün içinde gösteriyor (içe doğru %5 kenar payı) ama model `not_visible`
     diyorsa "Harita depo nesnesini görüş alanında gösteriyor ama görünmüyor." (`occluded` ise not yok). Güven değişmez.
   - **Koridor:** `unknown_object` iddiası sadece uçaktan sıradaki hedefe giden koridordaysa tutulur
     (0 ≤ boyuna ≤ mesafe + 50 m, |yanal| ≤ 60 m); değilse `dropped_claims`'e. Kamera yoksa hepsi tutulur.

## 3. Model seçimi

Hoca "Qwen 3.5, frozen" demişti. Ana model **Gemma 4 12B (`gemma4:12b-it-q4_K_M`)**. **Hocaya sorulacak** (henüz sorulmadı).
Küçük model karşılaştırması (23 Ara, aynı 68 sahne = `--suite quick`, hepsi v5 + yeni kod):

| | Gemma 4 12B | Gemma 4 e4b | Qwen 3.5 4B |
|---|---|---|---|
| Plan doğru (temel / görev / yanlış harita) | 100 / 100 / 100 | 100 / 96 / 100 | 100 / 93 / 100 |
| Aşama doğru (temel / görev / yanlış harita) | **95 / 96 / 80** | 75 / 89 / 65 | 70 / 50 / 35 |
| Kutu IoU (temel) | **0,67** | 0,41 | 0,53 |
| Olmayanı "gördü" (68 sahne) | **0** | **0** | 9 |
| Yanlış harita beklenen davranış | %55 | **%60** (benzer bina 2/4) | %50 |
| Gecikme p50 (ısınmış Mac) | 11–23 s | **7 s** | 11–13 s |

**Karar:** 12B ana model (öğretmen). e4b ikinci: hızlı, planlamada neredeyse aynı, kutuları zayıf → "P2-baseline (eğitimsiz)"
ve kaskad adayı. Qwen 3.5 4B elendi. Bulgu: prompt + kod küçük modeli **planlamada** yaklaştırıyor, **görmede** yaklaştırmıyor.
Qwen 3.5 **9B** sunucuda v5 + kodla ölçüldü: Bölüm 1a.

## 4. Test setleri ve sonuçlar (Gemma 4 12B q4, MacBook M3 Pro 18 GB)

`python -m uavlm.language.bench --models <model> --suite <base|missions|wrongmap|quick> --prompt <scene_vN> --out data/bench/<ad>`
- `base` 40 sahne · `missions` 14 görev × 2 = 28 · `wrongmap` 20 geliştirme + 16 **held-out** (kurallar tasarlanırken
  kullanılmadı: depo yok + başka kırmızı bina, depo kenarda kesik, taşınmış depo bulut altında, yolun solunda bina) ·
  `quick` 68 = temel setin yarısı + görevler + 20 wrongmap (model kıyası için).
- Zsh notu: döngüde argümanları değişkenle bölmek çalışmaz; fonksiyon kullan (`B() { ... --suite "$1" ...; }`).

| Set / sürüm | Plan doğru | Stale | Aşama | Not doğru | IoU | p50 |
|---|---|---|---|---|---|---|
| base v3 | %100 | 0 | %93 | – | 0,75 | 12 s |
| base v5 | %100 | 0 | %95 | – | 0,71 | 24 s* |
| base v6 + yeni kod | %100 | 0 | %90 | – | 0,74 | 16 s |
| missions v5 + kod | **%100** | **0** | %96 | %100** | 0,81 | 11 s |
| missions v6 + yeni kod | %93 | %7 | %100 | – | 0,78 | 14 s |

\* ısınmış dizüstü. ** "hangar" notu gerilemesinden önceki ölçüm.

Yanlış harita (20 geliştirme sahnesi; "not" = harita çelişkisi notu):

| Senaryo | v5 eski kod | **v5 + yeni kod** | v6 + yeni kod |
|---|---|---|---|
| Depo 64 m taşınmış (kutula + not) | 3/4, not 0/4 | 3/4, **not 4/4** | 2/4, not 4/4 |
| Depo yok ("görünmüyor" + not) | 4/4, not 0/4 | 4/4, **not 4/4** | 4/4, not 4/4 |
| Yol üstünde haritasız bina (bildir) | 0/4 | 0/4 | 0/4 |
| Yol dışında bina (bahsetme) | 4/4 | 4/4 | 4/4 |
| Benzer ikinci bina (doğrusunu seç) | 0/4 | 0/4 | 0/4 |
| Held-out 16 sahne | – | 9/16 | 9/16 |

Held-out ayrıntı (v5 + yeni kod): kenarda kesik depo 4/4 (yanlış alarm yok); depo yok + başka kırmızı bina 1/4 (model onu
depo sanıyor, kod "62–87 m … görüldü" diye uyarıyor); taşınmış depo bulut altında 0/4 (`occluded` yerine `not_visible`);
yolun solunda bina 4/4. **v6** (modelden tüm haritasız binaları istemek + benzer bina kuralı) hiçbir şey kazandırmadı,
"Kulenin üzerinden geç, sonra depoyu gözlemle" görevini iki kez stale'e düşürdü → elendi.

## 5. Hocanın beklentisi (mimari dokümanından)

Sabit hız şartı yok (dokümandaki sayılar "eşik değil, açıklama"). İstenen bir **araştırma karşılaştırması**: VLM "öğretmen";
**P0** senkron öğretmen (referans), **P1** asenkron, **P2** damıtılmış öğrenci (öğretmen çıktılarıyla eğitilmiş küçük model),
**P3** koşullu çağrı. Her profilde **bilgi yaşı** (kullanım anı − çekim anı = kuyruk + hesap + çıkış beklemesi), görev
tamamlama, kalibrasyon, kuyruk maliyeti ve **deadline kaçırma** raporlanır; süresi geçmiş sonuç reddedilir. İddialar ufka
göre (şimdi, 0,5–4 s) indekslenir; doğrulama 5 durumlu (SUPPORTED/CONTRADICTED/UNKNOWN/CONFLICT/STALE) ve kalibre.
Hızı makul ölçüde düşürmek yeterli; asıl iş ölçüm.

## 6. Onaylanan yol haritası (agy ile iki tur, 23 Ara; Berra model testlerini öne aldı)

Yapılan kısımlar Bölüm 1a'da: model kıyası, eğik kamera, C2, P0/P1/P3, karşı-olgusal XAI. Kalanlar: aynı anda bellekte
VRAM ölçümü, sahne zenginleştirme, P2, P3-cascade, gerçek görüntüler.

1. **Sunucu günü (24 GB):** 12B ve e4b ile `quick` + tam setler; **Qwen 3.5 9B v5 + kod** (adil kıyas); her çağrı için
   girdi/çıktı token, toplam süre, tepe VRAM logu; 12B + e4b **aynı anda bellekte** gecikme/VRAM ölçümü; e4b düşük IoU
   q4'ten mi diye kısa bir fp16 denemesi. Sonra **hoca onay kapısı**: öğretmen modeli, P2 damıtma kapsamı, P0 tanımı.
2. **Sahne zenginleştirme** (profillerden ve kalibrasyondan ÖNCE): eğik kamera (roll/pitch), 60/100/150 m, hareketli
   engeller (araç, vinç, duman), 60–180 s uzun uçuşlar. Küçük düzeltme: eksik hedef notuna görevdeki kelimeyi geri koy.
   Gerçek veri seti metadata'sını (intrinsics + poz + harita) şimdiden seç; 10–15 karelik erken deneme.
3. **Kontratlar + C2:** `Claim` şeması (zaman damgası, ufuk; statik bina vs hareketli engel), 5 durum öncelik tablosu
   (CONTRADICTED = güvenilir kanıtla çelişki; CONFLICT = iki kaynak, ör. harita vs görüntü, çelişiyor), `GroundingResult →
   seçici` kontratı + **minimal stub selector**, karar izi en baştan. Görünürlük görüntüden türetilir; sentetik bulut maskesi
   sadece "oracle üst sınır" ablasyonu. Kalibrasyon özelliklerle (metre sapma, kapsama, görünürlük, yaş/ufuk, modeller arası
   uyum), dev split'te fit, held-out'ta rapor. Sabit dev/test ayrımı (prompt/kural, kalibrasyon, damıtma ve rapor setleri karışmaz).
4. **Çalışma profilleri (M16):** P0 ("senkron oracle referans" + beklerken kör uçulan mesafe), P1 (süresi geçmiş sonuç
   reddedilir, kuyruk = en yeni kareyi yaz/eskiyi at, fallback = loiter), P2-baseline (eğitimsiz e4b), P3, **P3-cascade**
   (aşağıda) ve kontrol grubu **P3-12B-only**. Aynı uçuşlar, aynı saat, aynı grounder/guard/seçici. Rapor: bilgi yaşı
   p50/p95/p99, deadline kaçırma, kör mesafe, görev tamamlama, Brier/ECE, sessiz kaçırma oranı, GPU-saniye, tepe VRAM.
5. **Gerçek P2:** öğretmen çıktılarıyla küçük modele LoRA SFT (hoca onayından sonra).
6. **Karşı-olgusal XAI** (bir iddiayı çıkar → seçici kararı değişiyor mu?) + gerçek hava görüntüleriyle son doğrulama.

### P3-cascade (Berra'nın fikri: modellerin güçlü yanlarını birleştir)
- e4b her tetikte koşar (yeni görev, aşama değişimi, periyodik): plan + aşama + kaba iddialar.
- 12B sadece geometri önemliyken: hedefin görüntüde olması beklenirken, harita notu çıktığında, grounder CONFLICT/STALE
  dediğinde, kutu kenardayken. **e4b çıktısı gerekmeyen tetikler doğrudan 12B'ye gider** (sıralı gecikme yığılmasın);
  e4b sonrası yükseltmede 12B **en yeni kareyi** işler.
- 12B geçerli dönerse (aşama, plan, iddialar) **atomik** güncellenir; guard'dan geçmezse paket atılır.
- İki model >25 m (yerde) anlaşmazsa: çoğunluk oyu yok → kalibrasyon özelliği + CONFLICT / güven düşüşü. e4b'nin benzer
  bina üstünlüğü n=4 gürültü olabilir; e4b 12B'yi ezemez.
- Riskler: e4b hedefi kaçırırsa 12B hiç tetiklenmez → seyrek periyodik 12B taraması veya hafif dedektör tetiği; e4b'nin
  aşama hataları sahte tetik üretmesin → 2 kare onay (histerezis); e4b kutuları kötü olduğu için aşırı yükseltme →
  yükseltme oranını ölç, e4b için eşiği biraz gevşek tut; tek GPU'da paylaşılan kilit ve bekleme `queue_wait`'e yazılır.

### Berra'nın vereceği kararlar
- **Yol üstündeki haritasız bina (0/4):** (a) hafif, eğitimsiz açık-sözlük nesne dedektörü ikinci kanıt kanalı olarak
  eklensin mi, (b) "sadece VLM ile kapsam dışı" diye mi raporlansın?
- Hocaya: Qwen yerine Gemma; P2 için LoRA damıtma kapsamı.

### agy'nin onay şartları (kilitli)
1. Sunucu gününde 12B + e4b aynı anda bellekteyken VRAM/gecikme ölçümü ve Qwen 3.5 9B kıyası tamamlanmadan hocaya gidilmez.
2. P3-cascade'de e4b çıktısı gerektirmeyen tetikler doğrudan 12B'ye gider; cascade mutlaka P3-12B-only ile kıyaslanır.
3. C2 ile birlikte `GroundingResult → seçici` kontratı + minimal stub selector yazılır; karar izi baştan bağlanır.

## 6a. SIRADAKİ ASİSTANIN İLK GÖREVİ: planı değerlendir, öneri sun, "go" bekle (TAMAMLANDI, tarihçe)

Berra bu planın bağımsız bir gözle değerlendirilmesini istiyor. **Kod yazmadan önce** şunları yap:
1. Bu dosyayı, `docs/roles/berra.md`, `docs/ARCHITECTURE.md`, `docs/INTERFACES.md` ve `src/uavlm/language/interpreter.py`,
   `src/uavlm/grounding/projection.py`'yi oku. Testleri koş (58 geçmeli).
2. Bölüm 6'daki yol haritasını ve P3-cascade'i değerlendir: sıra doğru mu, eksik/gereksiz adım var mı, ilk adım için
   somut iş listesi ne (dosya, fonksiyon, test). Hocanın beklentisiyle (Bölüm 5) uyumunu kontrol et.
3. Açık kararlar için **gerekçeli tek bir öneri** ver (seçenekleri sırala, önerdiğini işaretle):
   - Yol üstündeki haritasız bina: (a) hafif, eğitimsiz açık-sözlük nesne dedektörü (hangisi, VRAM ne kadar) mı,
     (b) "sadece VLM ile kapsam dışı" raporlamak mı?
   - Sunucu gününde ilk ne koşulsun (Bölüm 7'deki sıra yeterli mi)?
4. Berra'ya Türkçe, kısa bir özet sun: **Önerim / Neden / İlk adımda yapılacaklar / Senden onay beklediğim kararlar.**
5. Berra **"go"** demeden kod yazma, dosya oluşturma, commit veya push yapma. "go" sonrası her adım için
   **Ne değişti / Neden / Doğrulama** ile raporla.

## 7. Çalıştırma

Kendi bilgisayarında (macOS / Windows, sunucu gerekmez): repo kökündeki `README.md` → "Kendi bilgisayarında çalıştırma".
Ollama her zaman yerelde çalışır (`127.0.0.1:11434`). Kurulum: `uv sync`.
