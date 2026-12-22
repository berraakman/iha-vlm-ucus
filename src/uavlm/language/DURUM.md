# VLM hattı: durum ve devir notu (22 Aralık 2026)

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
- `data/` gitignored: bench sonuçları ve demo sayfası repoda yok, sunucuda yeniden üretilir.

## 1. Proje (kısa)

Ders: Robot Tasarımı ve Uygulamaları. Doğal dil görevli **sabit kanatlı İHA**: görev metni + kamera görüntüsü →
dondurulmuş VLM → alt hedefler ve kontrol edilebilir iddialar → iddia doğrulama → rota adayları → risk-duyarlı seçim → NMPC → simülasyon.

| Kişi | Branch | İş |
|---|---|---|
| Recep Kaan Karaman | `feature/planning-control-rl` | 3B Dubins / kinodinamik arama, değerlendirme, seçim (kural → CVaR-PPO), NMPC |
| **Berra Akman** | `feature/vlm-grounding-xai` | **VLM (SceneInterpreter), CoverageProjector, ClaimGrounder, VLM çağrı profilleri, XAI, görev ekranı (`ui/`)** |
| Dilara Cömert | `feature/sim-estimation-eval` | Simülasyon, EKF, MissionTracker, CommandGate, senaryolar, değerlendirme |

Durum: `main` ve diğer iki branch `fa15ca4`'te (arayüzler, dokümanlar, UI iskeleti, requirements). Recep ve Dilara
henüz kod push etmedi. Bu branch, `main`'in üstüne 19 commit içeriyor (hepsi bu dosyada anlatılan VLM işi).

Mimari kuralları (VLM tarafını ilgilendirenler):
- Her çıktı `Header` taşır (`msg_id`, `source`, `stamp`, `parent_ids`).
- `ground_truth` sadece değerlendirmede kullanılır. `WorldMap` politika girdisidir; görünüş ve takma ad etiketleri önceden bilinen harita bilgisidir.
- VLM'in serbest metni kumandaya gitmez: sadece şemaya uyan, doğrulanmış çıktı plana girer. Komutu sadece `CommandGate` yazar.

## 2. Ne yapıldı (kod haritası)

`src/uavlm/language/`
- `interpreter.py`: `VlmSceneInterpreter` (M03–M05). Akış: prompt kur → backend → parse + şema →
  kod kuralları (aşağıda) → geçersizse hata mesajıyla **1 kez** tekrar sor → yine geçersizse son geçerli plan **stale** işaretli döner.
  Backend hatası/timeout'ta tekrar yok, doğrudan stale. Goal id'leri modeli değil kod verir (`(kind, target)` → sabit id).
  `CallRecord` her çağrının izini tutar (denemeler, hatalar, birleştirilen/düşürülen adımlar, düzeltilen aşama, silinen notlar, piksel kutular).
- `schema.py`: Pydantic şema (`phase`, `subgoals`, `claims`, `uncertainties`). Kutu **0–1000 normalize** koordinat
  (Gemma bu formatta çok daha iyi: IoU 0.85 vs piksel 0.61); kod `norm1000_to_pixels` ile piksele çevirir.
- `prompt.py`: şablon doldurma (`configs/prompts/scene_v*.md`, `string.Template`), harita satırları (yön + mesafe,
  görünüş ipucu, NO-FLY işareti, takma adlar), Türkçe ad eşleme (`normalize_tr`, `mentioned`: ek toleransı,
  p/ç/t/k yumuşaması, İ/ı), görevdeki fiil (`mission_verb`: Türkçe fiil sonda, nesneden sonraki ilk fiil).
- `backends.py`: `OllamaBackend` (timeout 120 s, `num_predict` 1024, `OLLAMA_HOST` ortam değişkenini okur), `BackendError`.
- `bench.py`: sabit tohumlu sentetik test setleri ve otomatik puanlama (aşağıda).
- `demo.py`: 8 karelik uçuşu modele verip `data/demo/index.html` üretir (mavi = model kutusu, sarı = gerçek; kendini yeniler).
- `smoke.py`: tek sahne hızlı deneme.

`src/uavlm/perception/synthetic.py`: yukarıdan bakan kamera ile sentetik sahne (çimen, ağaç, nehir, depo, köprü,
iniş alanı, kule, bulut) ve kesin gerçek kutular. Kamera şimdilik **nadir ve düz** (yatış/yunuslama yok).
`demo_world()`: home (`helipad_h`), depot (`red_roof`, `alias:bina`, `alias:ambar`), bridge (`over_river`), tower (`no_fly`).

`configs/prompts/`: `scene_v1` … `scene_v5` (varsayılan **v5**). Testler: `tests/vlm_grounding_xai/test_language.py` (**42/42 geçiyor**).

### Kod kuralları (Berra'nın kararları, çağrı içindeki sıra)
1. `_drop_unplannable`: haritada olmayan veya görevde adı (ya da takma adı) geçmeyen hedefe giden goto/observe adımı
   **silinir**, koddan bir not eklenir (`"hangar haritada yok; adım çıkarıldı."`). Modelin aynı adımla ilgili kendi notu silinir (sadece kodun notu kalır).
2. `_check_ids`: iddialarda bilinmeyen nesne → tekrar sor. NO-FLY etiketli nesneye goto/observe → tekrar sor. `return` sadece home'a.
3. `_check_verbs`: görev bir nesne için "gözlemle/incele…" diyorsa ve plan ona sadece goto yazdıysa → tekrar sor.
4. `_drop_completed`: MissionTracker'ın bitti dediği adımlar modelce tekrarlandıysa atılır.
5. `_merge_redundant_goto`: aynı nesnenin observe/return'ünden hemen önceki goto sessizce birleştirilir.
6. `_fix_return_phase`: sadece "return" kaldıysa aşama "return" yapılır (transit/search'ten her zaman; observe'den
   yalnızca gerçekten bitmiş adım varsa veya diğer adımları kod sildiyse; aksi halde bu "adım atlama" hatasıdır).
7. `_check_steps`: aşama ilk kalan adımla uyumlu olmalı; bitmemiş adım düşürülemez; `done` ise liste boş.
8. `_filter_no_fly_notes`: görevin istemediği yasak bölge hakkındaki notlar silinir.

### Prompt v5'in ana kuralları
Görünürlük sadece piksellerden; harita yön/mesafesi nereye bakılacağını söyler, kanıt değildir. Görevin fiili korunur
(observe → goto yapılmaz). Eksik hedef → adım çıkarılır + not. NO-FLY → adım çıkarılır, not sadece görev o nesneyi isterse.
"ve" = sırası serbest; "sonra/ardından/önce" = sıra sabit. Sadece görevin adını verdiği nesneler planlanır.
unknown_object sadece uçuşu/görevi etkileyebilecek şeyler için. Gerekçeler ≤ 8 kelimelik Türkçe cümle.

## 3. Model seçimi

Hoca "Qwen 3.5, frozen" demişti. Ölçümde **Gemma 4 12B (`gemma4:12b-it-q4_K_M`, 4-bit)** açık ara daha iyi çıktı ve
Berra onunla devam etmeye karar verdi (frozen = ağırlık değişmez, sadece prompt + kod; Gemma'da da aynısı).
**Hocaya sorulacak**: Qwen yerine Gemma kullanmak uygun mu? (henüz sorulmadı)

| Model (v1 prompt, 40 sahne, M3 Pro) | Doğru adım | Gecikme p50 | Not |
|---|---|---|---|
| Gemma 4 12B q4 | %97,5 | 12 s | uydurma 0 |
| Qwen 3.5 4B | %95 | 12 s | sahne başına 0,20 uydurma |
| Qwen 3.5 9B | %75 | 25 s | 6 timeout |
| Gemma 4 e4b (v3) | %97 | 7 s | IoU 0,54, 9 kaçırma → elendi |

## 4. Test setleri ve son sonuçlar (Gemma 4 12B q4, MacBook M3 Pro 18 GB)

`python -m uavlm.language.bench --models <model> --suite <set> --prompt <scene_vN> --out data/bench/<ad>`
- `base`: 40 sahne (uzak 10, depo görünür 10, depo bulut altında 8, köprü 8, eve dönüş 4), varsayılan görev.
- `missions`: 14 görev × 2 bakış = 28 (eş anlamlı fiiller, sıra, tek adım, iki gözlem, takma ad, eksik hedef, yasak bölge).
- `wrongmap`: 5 senaryo × 4 = 20 (depo taşınmış, depo yok, yol üstünde fazla bina, yol dışında fazla bina, benzer ikinci depo).

Puanlama: adım listesi, aşama (Berra'nın kuralları: goto → transit; observe + net görünür → observe; bulut altında →
search/observe; görüş dışı ve >150 m → transit, <150 m → transit/search; sadece dönüş → return), iddia doğruluğu,
kutu IoU, kaçırma/uydurma, güven (Brier), not (flag_ok), yanlış harita davranışı (map_ok), gecikme.

| Set / sürüm | Doğru adım | İlk denemede geçerli | Stale | Aşama | Not doğru | IoU | p50 / p95 |
|---|---|---|---|---|---|---|---|
| base v1 | %95 | %97 | 0 | – | – | 0,71 | 12 / – s |
| base v2 | %90 | %95 | 0 | – | – | 0,76 | |
| base v3 | %100 | %100 | 0 | %93 | – | 0,75 | 12 / 14 s |
| base v5 | %100 | %100 | 0 | %95 | – | 0,71 | 24 / 69 s * |
| missions v3 | %73 | %54 | %15 | %100 | %50 | 0,79 | |
| missions v4 | %69 | %69 | %8 | %88 | %75 | 0,77 | |
| missions v5 | %86 | %86 | %7 | %96 | %100 | 0,81 | 11 / 28 s |
| **missions v5 + kod kuralları** | **%100** | %93 | **0** | %96 | %100 | 0,81 | 11 / 15 s |
| wrongmap v5 (ilk ölçüm) | %100 | %100 | 0 | %80 | %0 | 0,62 | 13 / 15 s |

\* base v5 gecikmesi muhtemelen dizüstünün ısınmasından (çıktı sadece %12 uzadı); sunucuda tekrar ölçülmeli.
base v5'te görünen nesneyi kaçırma 1 → 3 (bridge-04, bridge-07, home-00); gürültü olabilir, tekrar bakılacak.

### wrongmap ayrıntısı (B adımında düzeltilecek, kararlar bekliyor)
| Senaryo | İstenen (Berra'nın kararı) | Sonuç |
|---|---|---|
| Depo 64 m taşınmış | gerçek yerini kutula + "haritadakinden farklı" notu | kutu 3/4 doğru, not 0/4 |
| Depo yok | "görünmüyor" iddiası + not, plan aynı | iddia 4/4, not 0/4 |
| Yol üstünde fazla bina | unknown_object + kutu | **0/4** |
| Yol dışında fazla bina | hiç bahsetme | 4/4 (ama hiç bildirmediği için anlamsız) |
| Benzer kırmızı çatılı ikinci bina | kutu gerçek depoda | **0/4** (1 kez benzeri kutuladı, 3 kez "depo görünmüyor") |

Model 20 sahnenin hiçbirinde not yazmadı. **Berra'ya sorulacak 3 karar** (önerilenler ilk sırada):
1. Harita çelişkisi notunu kim yazsın: kod, C1 izdüşümünden sonra metre cinsinden (önerilen) / prompt kuralı / ikisi birden.
2. Yol üstündeki fazla bina: prompt kuralı + örnek (önerilen) / A5 engel setine bırak / binalar bildirilmesin.
3. Benzer bina: prompt kuralı + C1 sonrası kutunun haritaya uzaklığını kod kontrol etsin (önerilen) /
   model tüm adayları versin, kod seçsin (şema değişir, ekiple konuşulmalı) / sadece prompt.

## 5. Plan ve sıradaki işler

Sıralı plan (Berra onayladı):
- **A. Ölçümü genişlet**: A1 aşama + güven ✅, A2 görev çeşitliliği ✅, A3 yanlış harita ✅ (ölçüldü, düzeltme B'de),
  **A4** kamera 60/100/150 m irtifa ve ±20–30° yatış (sentetik kameraya eğim desteği gerekiyor),
  **A5** engeller (araç, vinç, duman) için unknown_object, **A6** hepsini koş ve hata listesi çıkar.
- **B. Bulguları düzelt**: her biri için önce "prompt mu kod mu" diye sor; 40 temel sahnede gerileme kontrolü yap.
  Bekleyenler: yukarıdaki 3 wrongmap kararı; bulut sahnelerinde aşamanın "transit" çıkması; köprüyü kaçırma (noret-b, base'deki 3 kaçırma).
- **C. Adım 2**: C1 kutu → yer izdüşümü (eğik kamera dahil, kutu hatası metre), C2 ClaimGrounder (5 durum:
  SUPPORTED / CONTRADICTED / UNKNOWN / CONFLICT / STALE, güven kalibrasyonu, histerezis), C3 VLM çağrı tetikleri.
- **D. Gerçek hava görüntüleri** (hangi veri seti: Berra'ya sor).
- **E. Gecikme**: kısa çıktı, görüntü boyutu, e4b yedek, çağrı politikası, sunucu GPU / vLLM.
- **F. Paylaş**: test raporunu güncelle, hocaya Gemma sorusu, `interface/claim-bbox` önerisi (iddianın piksel kutusu
  şu an sadece `CallRecord.claim_bboxes`'ta; `Claim` mesajında alan yok), push sadece onayla.

Bilinen eksikler:
- Güven değerleri bilgisiz (hep 0,90 / 0,95 / 1,0); kalibrasyon C2'de, zor veriyle.
- Sentetik kamera eğimsiz; gerçek görüntüyle hiç denenmedi.
- `Claim.region_center_ne` boş (C1 bekliyor); `CoverageProjector`, `ClaimGrounder`, `uavlm.grounding`, `uavlm.xai` henüz yok.
- UI hâlâ sahte veriyle; FastAPI + WebSocket bağlantısı yapılmadı.
- Gecikme 11–13 s (M3 Pro); uçuşta senkron çağrı için çok yavaş → asenkron/koşullu çağrı (E, C3).

## 6. Sunucuda çalıştırma (24 GB VRAM, Linux + CUDA)

```bash
git clone <repo> && cd iha-vlm-ucus && git checkout feature/vlm-grounding-xai
python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip && pip install -r requirements/vlm.txt
pip install -e .                                 # uavlm paketini kurar (src/ düzeni)
curl -fsSL https://ollama.com/install.sh | sh    # Ollama (servis olarak başlar)
ollama pull gemma4:12b-it-q4_K_M
python -m pytest -q tests/vlm_grounding_xai      # 42 test geçmeli (model gerektirmez)
python -m uavlm.language.smoke --quiet           # tek sahne, modelin cevap verdiğini görmek için
python -m uavlm.language.bench --models gemma4:12b-it-q4_K_M --suite base     --out data/bench/srv-base
python -m uavlm.language.bench --models gemma4:12b-it-q4_K_M --suite missions --out data/bench/srv-missions
python -m uavlm.language.bench --models gemma4:12b-it-q4_K_M --suite wrongmap --out data/bench/srv-wrongmap
python -m uavlm.language.demo --no-open          # data/demo/index.html
```

Sunucuda bakılacaklar (karar Berra'nın):
- Aynı model ve prompt ile sonuçlar Mac'tekiyle aynı mı (doğruluk), gecikme ne kadar düştü (p50/p95)?
- `nvidia-smi` ile VRAM kullanımı. 24 GB'a 8-bit (`gemma4:12b-it-q8_0`, ~13 GB) de sığar; daha önce "8-bit'i boşver"
  denmişti, sunucuda tekrar gündeme gelirse Berra'ya sor.
- Ollama başka makinedeyse: `export OLLAMA_HOST=http://<host>:11434`.
- vLLM (E adımı) sadece Linux + CUDA'da; backend olarak henüz yazılmadı.
