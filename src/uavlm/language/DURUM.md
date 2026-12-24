# VLM hattı: durum ve devir notu (22–25 Aralık 2026)

Bu dosya VLM hattında çalışacak ekip üyeleri için yazıldı. Önce bunu oku,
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
- **Gizlilik:** Mimari, hocanın yayımlanmamış tez çalışmasına dayanıyor. Hocanın PDF'i, fotoğrafı, plan PDF'i ve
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
isteğiyle `main`'e alındı. Recep'in planlama kodu 24 Aralık'ta `main`'e girdi. **Güncel durum Bölüm 0a'da**; sonraki bölümlerdeki eski
ölçümler tarihçe olarak duruyor.

## 0a. Zorunlu deneyler: sonuçlar (24 Aralık 2026) — EN GÜNCEL

Kod sürümü: `14f461a` (`main`). Deneyler `uavlm.xai.experiments` ile uçuldu, rapor uçuş loglarından otomatik çıktı
(`uv run python -m uavlm.xai.experiments report`). Model yerel Ollama'da `gemma4:12b`.

| Koşu | Uçuş | Durum |
|---|---|---|
| S1 VLM'siz kol (B1), 14 görev, seed 0–2 | 42 | Bitti |
| S1 VLM'li kol (`VLM-P3-V8-OURS`), 14 görev, seed 0–2 | 42 | Bitti |
| S2 ana koşu: anahtar kelimeli yorumlayıcı + enjekte iddia, hedef kaydırmalı düzenek, seed 0–9 | 120 | Bitti |
| S2-VLM: aynı düzenek, yorumlayıcı tam VLM hattı, seed 0–2 | 36 | Bitti |

Toplam 240 uçuş, kullanılamayan uçuş yok. Tam loglar repoya konmaz (`runs/`). Son özet: `results/deneyler-son/`
(S1 + S2-VLM + S7 raporu ve ana S2 raporu). Makale düzeninde rapor PDF'i yerelde tutuluyor, repoya konmuyor.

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
- Gerçek VLM ile tekrar (S2-VLM, 3 seed, 36 uçuş): B2 3/15, B3 0/15; zarar yine yalnız "depo 250 m"den (süre %49–88
  uzuyor), B3'te CONTRADICTED. Tek başına zayıf (Fisher p ≈ 0,1) ama ana sonucu gerçek modelle doğruluyor.
  B2'nin seed 0 temiz uçuşu (142 s) diğer temiz uçuşlardan (~115 s) yavaş.
- Zayıflık sürüyor: her karede tekrar eden hayali binayı B3 de kabul ediyor (`grounder.py` "≥2 ayrı karede aynı yerde
  → SUPPORTED"); bu deneyde zarar eşiğine ulaşmadı. Zarar görev kaybı değil gecikme; %5 eşiği değiştirilmedi.
- Yeniden üretmek (~10–15 dk, VLM gerekmez):
  `uv run python -m uavlm.xai.experiments fly --only S2 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 6 --out runs/s2-retarget-10`
  ardından `report --out runs/s2-retarget-10`.

**S7 — Açıklama kararın gerçek nedenini gösteriyor mu? KISMEN (%91,9).**
- S1 ve S2-VLM uçuşlarından 111'inin 12.492 kararı logdan birebir yeniden üretildi (9 VLM'siz uçuşta plan yok, karar
  yok). Kararı değiştiren etkenlerin hepsi 11.486 kararın açıklamasında yazıyor.
- Açıklamada hiç yazmayan etkenler: "önceki rotada kalma" (782 karar) ve "manevra zorluğu" (209 karar).
- "Yasak bölge" gerekçesiyle elenen 14.770 adayın hepsinde gerekçe doğru (bölge kaldırılınca gerekçe düşüyor).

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
`tests/vlm_grounding_xai/` (güncel sayı: 230 test).

### Kod kuralları (Berra'nın kararları, çağrı içindeki sıra)
1. `_drop_unplannable`: haritada olmayan veya görevde adı geçmeyen hedefe giden goto/observe adımı **silinir**, kod notu eklenir;
   modelin o adımla ilgili notu silinir. Kod notu görevdeki asıl kelimeyi içerir (eski gerileme düzeltildi).
2. `_check_ids`: iddiada bilinmeyen nesne → tekrar sor. NO-FLY nesneye goto/observe → tekrar sor. `return` sadece home'a.
3. `_check_verbs`: görev "gözlemle/incele…" diyorsa ve plan sadece goto yazdıysa → tekrar sor.
4. `_drop_completed`, 5. `_merge_redundant_goto`, 6. `_fix_return_phase`, 7. `_check_steps`, 8. `_filter_no_fly_notes` (değişmedi).
9. **`_ground` (yeni, 23 Ara, iki turda gözden geçirildi):** kutular bir kez yere izdüşürülür →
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
Qwen 3.5 **9B** de v5 + kodla ölçüldü; ana model Gemma 4 12B olarak kaldı.

## 4. Test setleri ve sonuçlar (Gemma 4 12B q4)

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

## 7. Çalıştırma

Kendi bilgisayarında (macOS / Windows): repo kökündeki `README.md` → "Kendi bilgisayarında çalıştırma".
Ollama her zaman yerelde çalışır (`127.0.0.1:11434`). Kurulum: `uv sync`.
