<div align="center">

<img src="docs/assets/afis.svg" alt="XAI-VLM Otonom Uçuş Sistemi" width="100%">

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/paket-uv-DE5FE9)
![Ollama](https://img.shields.io/badge/VLM-Gemma%204%2012B%20·%20Ollama-000000)
![React](https://img.shields.io/badge/ekran-React%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![Durum](https://img.shields.io/badge/zorunlu%20deneyler-tamamlandı-2E7D32)

**Robot Tasarımı ve Uygulamaları Dersi Projesi**

</div>

> Mimari, ders hocasının yayımlanmamış çalışmasına dayanır. Repo private kalır; hocanın materyali ve rapor PDF'leri
> repoya konmaz.

---

## İçindekiler
- [Ne yapıyor](#ne-yapıyor)
- [Sonuçlar bir bakışta](#sonuçlar-bir-bakışta)
- [Sistem akışı](#sistem-akışı)
- [Görev ekranı](#görev-ekranı)
- [Kurulum](#kurulum)
- [Çalıştırma](#çalıştırma)
- [Zorunlu deneyler](#zorunlu-deneyler)
- [Repo düzeni](#repo-düzeni)
- [Sınırlar ve açık işler](#sınırlar-ve-açık-işler)
- [Ekip ve çalışma düzeni](#ekip-ve-çalışma-düzeni)

## Ne yapıyor
Uçağa Türkçe bir görev verilir: *“Kırmızı çatılı depoyu incele, sonra köprünün üzerinden uç ve iniş bölgesine geri dön.”*

1. **Anlama:** Dondurulmuş bir görsel-dil modeli (yerel Ollama'da Gemma 4 12B) görev metnini, kamera karesini ve
   haritayı okuyup şemalı bir çıktı üretir: alt hedefler ve sahne iddiaları. Planda Qwen 3.5 öngörülmüştü; kullanılan
   model Gemma 4 12B'dir, `UAVLM_MODEL` başka bir yerel modeli seçer.
2. **Doğrulama:** Her iddia kamera kapsamı, harita ve kanıt yaşına göre
   `SUPPORTED` / `UNKNOWN` / `STALE` / `CONFLICT` / `CONTRADICTED` olarak işaretlenir.
3. **Planlama:** 3B Dubins, Hybrid A\* ve optimizasyon tabanlı aday rotalar üretilir; risk-duyarlı seçici
   (kural tabanlı, CVaR-PPO) birini seçer.
4. **Uçuş:** NMPC rotayı izler, `CommandGate` komutu 6 serbestlik dereceli simülatöre yazar.

**Mimari kuralları**
- Her çıktı `Header` taşır: kimlik, zaman damgası, kaynak girdiler (`parent_ids`).
- Simülatörün gerçek değerleri yalnız değerlendirmede kullanılır; politika modülleri EKF tahminini görür.
- Uçağa yalnız `CommandGate` komut yazar; geç veya başarısız çözümde uçak bekleme turuna (loiter) girer.
- VLM'in serbest metni kumandaya asla ulaşmaz; yalnız şemaya uyan, doğrulanmış iddialar planlamaya girer.
- Elenen her aday rotanın ilk ihlal ettiği kısıt kaydedilir.

## Sonuçlar bir bakışta
Toplam 240 simülasyon uçuşu; değerlendirme tamamen uçuş loglarından otomatik yapılır.

| | Soru | Sonuç | Kanıt |
|---|---|---|---|
| **S1** | Dil/görü bilgisi görev başarısını artırıyor mu? | **Evet** | Görevini bitiren uçuş: VLM'siz **9/42**, VLM'li **42/42**. 14 görevin 11'inde VLM daha iyi, hiçbirinde daha kötü (işaret testi p = 0,001) |
| **S2** | İddia doğrulama yanlış iddiaların zararını sınırlıyor mu? | **Evet** | Zarar gören uçuş: doğrulama kapalı **10/50**, açık **0/50** (Fisher p = 0,0012; 10 seed). Gerçek VLM ile 3/15'e karşı 0/15 |
| **S7** | Açıklamalar kararın gerçek nedenini gösteriyor mu? | **Kısmen** | 12.492 kararın **%91,9**'u tam açıklanıyor; iki etken açıklamada hiç yer almıyor |

<img src="docs/assets/sonuclar.svg" alt="Sonuçlar" width="100%">

Ayrıntılı otomatik raporlar `results/deneyler-son/` altındadır. Ayrıntılar ve sınırlar için
[Zorunlu deneyler](#zorunlu-deneyler) bölümüne bakın.

## Sistem akışı
<img src="docs/assets/mimari.svg" alt="Sistem mimarisi" width="100%">

Kontrol döngüsü (0,1 s) VLM'i beklemez; VLM cevabı geç kalırsa uçak son geçerli planla ya da bekleme turuyla devam eder.
Modül ayrıntısı `docs/ARCHITECTURE.md`, mesaj sözleşmesi `docs/INTERFACES.md`.

## Görev ekranı
Görev metni yazılır, uçak haritada izlenir; seçilen rota, elenen rotalar ve elenme nedenleri, gimbal kamera görüntüsü, görev
adımları ve sistemin “neden bu rotayı seçtim” açıklaması gerçek 6DOF `trace.jsonl` kayıtlarıyla aynı ekranda görünür.

<img src="docs/assets/gorev_ekrani.png" alt="Görev ekranı" width="100%">

## Kurulum
Gerekenler: [uv](https://docs.astral.sh/uv/) >= 0.13 (Python 3.13 otomatik yönetilir) ve
[Ollama](https://ollama.com/download). VLM her zaman bu bilgisayardaki Ollama'dan çalışır (`127.0.0.1:11434`).

```bash
uv sync
ollama pull gemma4:12b          # ~10 GB boş bellek; daha azında gemma4:e4b ve UAVLM_MODEL=gemma4:e4b
```

Kod kontrolleri:
```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```
Canlı ekran sunucusu için `uv sync --extra server`.

## Çalıştırma
Tek uçuş, deney matrisi ve görüntüleyici:
```bash
uv run python scripts/run_mission.py --scenario configs/scenarios/depo_gozlem.yaml --method VLM-P1
uv run python scripts/run_mission.py --wind 8 --gust 1 --delay 0.1        # VLM'siz baseline, rüzgâr ve gecikme
uv run python scripts/run_experiments.py configs/scenarios/matrices/smoke.yaml
uv run python scripts/view.py                                             # http://127.0.0.1:8765
```
Her uçuşun karar izi `runs/<id>/trace.jsonl`'dadır. Komutların tamamı `scripts/README.md`'de.

Görev ekranı (gerçek 6DOF `trace.jsonl` oynatıcı):
```bash
cd ui && npm install && npm run dev
```

## Zorunlu deneyler
| | Düzenek |
|---|---|
| **S1** | 14 Türkçe görev × 3 seed. VLM'siz anahtar kelime yorumlayıcı (B1) ile tam sistem (`VLM-P3-V8-OURS`); planlayıcı, seçici ve NMPC iki kolda aynı |
| **S2** | Sabit görev, bilerek eklenen 5 tür yanlış iddia. B2 doğrulama kapalı, B3 açık. Zarar: görev kaybı ya da süre/yolun %5'ten fazla uzaması |
| **S7** | Her rota kararı logdan birebir yeniden üretilir; etkenler tek tek kaldırılıp kararı değiştirenlerin açıklamada geçip geçmediğine bakılır |

<details>
<summary><b>Deney komutları</b></summary>

Gruplar: `S1-B1`, `S1-VLM`, `S2`, `S2-VLM`. VLM'li gruplar tek Ollama kullandığı için `--workers 1` ile koşulur.
```bash
uv run python -m uavlm.xai.experiments fly --only S1-B1 --seeds 0 1 2 --workers 6
uv run python -m uavlm.xai.experiments fly --only S1-VLM --seeds 0 1 2 --workers 1
uv run python -m uavlm.xai.experiments fly --only S2 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 6 --out runs/s2-retarget-10
uv run python -m uavlm.xai.experiments fly --only S2-VLM --seeds 0 1 2 --workers 1
uv run python -m uavlm.xai.experiments report                             # runs/deneyler/rapor.md + rapor.json
uv run python -m uavlm.xai.experiments report --out runs/s2-retarget-10
```
Varsayılan çıktı klasörü `runs/deneyler/`; `--out` başka klasör verir. Biten uçuş (`metrics.json` var) tekrar
uçulmaz, yarım kalan koşu aynı komutla sürer. Tam loglar `runs/` altındadır ve commit edilmez.
</details>

**S2 hakkında bilinmesi gerekenler**

<p align="center"><img src="docs/assets/s2_ucus_yolu.svg" alt="S2 uçuş yolu" width="62%"></p>

Depo yanlış yerde gösterildiğinde doğrulama kapalı uçak (kırmızı) yanlış konum ile gerçek depo arasında gidip gelir;
doğrulama açık uçak (mavi) temiz uçuşla aynı yolu izler (gerçek VLM, seed 1).

- Doğrulamadan geçen bir hedef iddiası, ilgili git/gözlemle hedefini iddianın gösterdiği yere taşır. Bu davranış
  yalnız deney düzeneğindedir (`xai/injection.py`), sistemde yoktur; iki kolda aynıdır, tek fark doğrulamadır.
- Zararın tamamı “depo 250 m yanlış yerde” iddiasından gelir ve gecikme biçimindedir (görev süresi %80, yol %87
  uzar); görev yine tamamlanır.
- Bilinen zayıflık: her karede tekrar eden hayali bir nesne doğrulamadan geçiyor.

## Repo düzeni
<details>
<summary><b>Klasörler ve sorumlular</b></summary>

| Yol | İçerik | Sorumlu |
|---|---|---|
| `src/uavlm/interfaces/` | mesajlar ve modül protokolleri (`messages.py`, `modules.py`) | ortak |
| `src/uavlm/sim/` | 6DOF simülatör (Aerosonde sınıfı), rüzgâr/hamle, gecikmeli sensörler, gimbal kamera | Dilara |
| `src/uavlm/estimation/` | rüzgâr kestirimli EKF | Dilara |
| `src/uavlm/runtime/` | ana döngü, görev takibi, `CommandGate`, karar izi | Dilara |
| `src/uavlm/eval/` | baseline B0, yöntem kaydı, metrikler, deney koşucusu, görüntüleyici | Dilara |
| `src/uavlm/perception/` | kamera kapsamı | Berra |
| `src/uavlm/language/` | VLM yorumlayıcı, şema, çağrı profilleri, ikinci bakış | Berra |
| `src/uavlm/grounding/` | 5 durumlu iddia doğrulama | Berra |
| `src/uavlm/xai/` | karar izi analizi, etken kaldırma, zorunlu deneyler ve rapor | Berra |
| `src/uavlm/planning/` | aday üretimi, fizibilite, süpervizör | Recep |
| `src/uavlm/selection/` | kural tabanlı ve öğrenilmiş seçici | Recep |
| `src/uavlm/control/` | NMPC, kinematik MPC | Recep |
| `src/uavlm/learning/` | RL ortamı, CVaR-PPO | Recep |
| `configs/` | `platform.yaml`, `scenarios/` (matrisler dahil), `prompts/` | Dilara / Berra |
| `ui/` | görev ekranı (React + TypeScript + Vite), salt okunur | Berra |
| `docs/` | mimari, arayüz, rol dokümanları, `UI.md`, `reports/` | ortak |
| `results/` | zorunlu deneylerin son özeti (`deneyler-son/`) | Berra |
</details>

## Sınırlar ve açık işler
- Tek sentetik dünya, sentetik kamera görüntüsü ve az seed (S1 ile VLM'li S2'de 3). Gerçek hava görüntüsü ve başka
  harita yok.
- S1'deki VLM'siz kol basit bir anahtar kelime eşleştiricisidir; görselsiz bir dil modeline karşı ölçülmedi.
- Açık: haritayı bilmeyen “ikinci bakış” çağrısı doğrulamaya bağımsız kanıt olarak bağlanacak
  (`grounding/grounder.py`, `language/second_look.py`); ardından S1-VLM ve S2-VLM yeniden koşulacak.
- Açık: “önceki rotada kalma” ve “manevra zorluğu” etkenleri açıklama metnine eklenecek (`selection/rule_based.py`).

## Ekip ve çalışma düzeni
| Kişi | Rol | Branch |
|---|---|---|
| Recep Kaan Karaman | planlama, kontrol, pekiştirmeli öğrenme | `feature/planning-control-rl` |
| Berra Akman | VLM, iddia doğrulama, açıklanabilirlik, görev ekranı | `feature/vlm-grounding-xai` |
| Dilara Cömert | simülasyon, durum kestirimi, değerlendirme | `feature/sim-estimation-eval` |

- Herkes kendi `feature/*` branch'inde ve kendi paketlerinde çalışır; `main`'e doğrudan push yok, yalnız Pull Request.
- Ortak dosyalar (`src/uavlm/interfaces/`, `docs/`, `README.md`, `pyproject.toml`, `uv.lock`) `interface/<konu>`
  branch'inde değişir ve üç onay gerekir. `messages.py` değişirse `ui/src/types/interfaces.ts` aynı PR'da güncellenir.
- Kod, tanımlayıcılar ve commit mesajları İngilizce; dokümanlar Türkçe. Model ağırlıkları, log, veri, PDF ve görsel
  commit edilmez.
