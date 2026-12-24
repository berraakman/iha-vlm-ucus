# iha-vlm-ucus

Doğal dil görevli sabit kanatlı İHA için görsel-dil destekli otonom uçuş mimarisi
(Robot Tasarımı ve Uygulamaları dersi). Mimari, ders hocasının yayımlanmamış çalışmasına dayanır; repo private kalır.

## Ne yapıyor
Türkçe doğal dil görev metni, dondurulmuş bir VLM'e (yerel Ollama'da Gemma 4 12B; `UAVLM_MODEL` başka bir yerel
modeli seçer) yapılandırılmış çıktı şemasıyla verilir. Planda Qwen 3.5 öngörülmüştü, kullanılan model Gemma 4 12B'dir.
VLM çıktısı alt hedeflere ve iddialara dönüşür. İddialar kamera kapsamına göre doğrulanır
(SUPPORTED / UNKNOWN / STALE / CONFLICT / CONTRADICTED). Planlayıcı aday rotalar üretir (3B Dubins, Hybrid A\*,
optimizasyon), risk-duyarlı seçici (kural tabanlı, CVaR-PPO) birini seçer, NMPC izler, `CommandGate` komutu
6DOF simülatöre yazar.

Mimari kuralları (pazarlıksız):
- Her çıktı `Header` taşır: kimlik, zaman damgası, kaynak girdiler (`parent_ids`).
- Simülatörün gerçek değerleri yalnız değerlendirmede kullanılır; politika modülleri EKF tahminini kullanır.
- Uçağa yalnız `CommandGate` komut yazar; geç veya başarısız çözümde loiter.
- VLM'in serbest metni kumandaya asla ulaşmaz; yalnız şemaya uyan, doğrulanmış iddialar planlamaya girer.
- Elenen her aday rotanın ilk ihlal ettiği kısıt kaydedilir.

## Akış
```
görev metni + kamera ─► VLM (frozen, şemalı çıktı) ─► alt hedefler + iddialar
                                                            │
                          kamera kapsamı ─► iddia doğrulama ┘  (SUPPORTED/UNKNOWN/STALE/CONFLICT/CONTRADICTED)
                                                            ▼
   aday rotalar (Dubins 3B, Hybrid A*, optimizasyon) ─► fizibilite filtresi ─► seçici (kural / CVaR-PPO)
                                                            ▼
   6DOF simülatör ◄── CommandGate ◄── NMPC ◄── referans süpervizörü
        │
        └─► sensörler ─► EKF ─► (tüm politika modülleri)
```
Hızlar: VLM ve doğrulama ~1 s, planlama/seçim ~1 s, EKF → NMPC → CommandGate 0,1 s (VLM'i beklemez).
Modül ayrıntısı `docs/ARCHITECTURE.md`, mesaj sözleşmesi `docs/INTERFACES.md`.

## Repo düzeni
| Yol | İçerik | Sahibi |
|---|---|---|
| `src/uavlm/interfaces/` | mesajlar ve modül protokolleri (`messages.py`, `modules.py`) | ortak |
| `src/uavlm/sim/` | 6DOF simülatör (Aerosonde sınıfı), rüzgâr/hamle, gecikmeli sensörler, gimbal kamera | Dilara |
| `src/uavlm/estimation/` | rüzgâr kestirimli EKF | Dilara |
| `src/uavlm/runtime/` | ana döngü, görev takibi, `CommandGate`, karar izi | Dilara |
| `src/uavlm/eval/` | baseline B0, yöntem kaydı, metrikler, deney koşucusu, görüntüleyici | Dilara |
| `src/uavlm/perception/` | kamera kapsamı | Berra |
| `src/uavlm/language/` | VLM yorumlayıcı, şema, çağrı profilleri, ikinci bakış | Berra |
| `src/uavlm/grounding/` | 5 durumlu iddia doğrulama | Berra |
| `src/uavlm/xai/` | karar izi analizi, karşı-olgusal, zorunlu deneyler ve rapor | Berra |
| `src/uavlm/planning/` | aday üretimi, fizibilite, süpervizör | Recep |
| `src/uavlm/selection/` | kural tabanlı ve öğrenilmiş seçici | Recep |
| `src/uavlm/control/` | NMPC, kinematik MPC | Recep |
| `src/uavlm/learning/` | RL ortamı, CVaR-PPO | Recep |
| `configs/` | `platform.yaml`, `scenarios/` (matrisler dahil), `prompts/` | Dilara / Berra |
| `ui/` | görev ekranı (React + TypeScript + Vite), salt okunur | Berra |
| `docs/` | mimari, arayüz, rol dokümanları, `UI.md`, `reports/` | ortak |
| `results/` | zorunlu deneylerin son özeti (`deneyler-son/`) | Berra |

## Kurulum ve kontroller
Gerekenler: [uv](https://docs.astral.sh/uv/) >= 0.13 (Python 3.13 otomatik yönetilir) ve [Ollama](https://ollama.com/download).
VLM her zaman bu bilgisayardaki Ollama'dan çalışır (`127.0.0.1:11434`).
```bash
uv sync
ollama pull gemma4:12b          # ~10 GB boş bellek; daha azında gemma4:e4b ve UAVLM_MODEL=gemma4:e4b

uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```
Canlı ekran sunucusu için `uv sync --extra server`.

Görev ekranı (sahte veriyle çalışır):
```bash
cd ui && npm install && npm run dev
```

Tek uçuş, deney matrisi ve görüntüleyici:
```bash
uv run python scripts/run_mission.py --scenario configs/scenarios/depo_gozlem.yaml --method VLM-P1
uv run python scripts/run_mission.py --wind 8 --gust 1 --delay 0.1        # VLM'siz baseline, rüzgâr ve gecikme
uv run python scripts/run_experiments.py configs/scenarios/matrices/smoke.yaml
uv run python scripts/view.py                                             # http://127.0.0.1:8765
```
Her uçuşun karar izi `runs/<id>/trace.jsonl`'dadır. Komutların tamamı `scripts/README.md`'de.

## Zorunlu deneyler
| # | Soru |
|---|---|
| S1 | Dil/görü bilgisi görev başarısını artırıyor mu? (VLM'siz B1 ile tam sistem `VLM-P3-V8-OURS`, 14 görev) |
| S2 | İddia doğrulama yanlış VLM iddialarının zararını sınırlıyor mu? (B2 doğrulama kapalı, B3 açık) |
| S7 | Açıklamalar kararın gerçek nedenini gösteriyor mu? (logdan karşı-olgusal yeniden üretim) |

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

## Sonuçlar
| # | Sonuç | Özet |
|---|---|---|
| S1 | EVET | Görevini bitiren uçuş: VLM'siz 9/42, VLM'li 42/42. 14 görevin 11'inde VLM daha iyi, 0'ında daha kötü (işaret testi p = 0,001) |
| S2 | EVET (zarar azaldı) | Zarar gören uçuş: B2 10/50, B3 0/50 (Fisher p = 0,0012; anahtar kelimeli yorumlayıcı, 10 seed). Gerçek VLM ile 3/15'e karşı 0/15 (3 seed) |
| S7 | KISMEN | 12.492 kararın %91,9'u tam açıklanıyor; "önceki rotada kalma" ve "manevra zorluğu" açıklamada hiç yer almıyor |

S2 notları:
- S2 düzeneğinde doğrulamadan geçen hedef iddiası, ilgili goto/observe hedefini iddianın yerine taşır. Bu yalnız
  deney düzeneğinde vardır (`xai/injection.py`), sistemde yoktur. İki kolda aynıdır; tek fark doğrulamadır.
- Zararın tamamı "depo 250 m yanlış yerde" iddiasından gelir. Zarar gecikmedir (süre/yol %5'ten fazla uzar);
  görev yine tamamlanır.
- Bilinen zayıflık: her karede tekrar eden hayali bir nesne doğrulamadan geçiyor.

Son özet (otomatik raporlar) `results/deneyler-son/` altındadır. Tam rapor PDF'i repo dışında tutulur.

## Sınırlar ve açık işler
- Tek sentetik dünya, sentetik kamera, az seed (S1 ve VLM'li S2'de 3). Gerçek hava görüntüsü ve başka harita yok.
- S1'deki B1 basit bir anahtar kelime eşleştiricisidir; görselsiz bir dil modeli tabanına karşı ölçülmedi.
- Açık: haritayı bilmeyen "ikinci bakış" çağrısı doğrulamaya bağımsız kanıt olarak bağlanacak
  (`grounding/grounder.py`, `language/second_look.py`); ardından S1-VLM ve S2-VLM yeniden koşulacak.
- Açık: "önceki rotada kalma" ve "manevra zorluğu" etkenleri açıklama metnine eklenecek (`selection/rule_based.py`).

## Ekip ve çalışma düzeni
| Kişi | Rol | Branch |
|---|---|---|
| Recep Kaan Karaman | planlama, kontrol, RL | `feature/planning-control-rl` |
| Berra Akman | VLM, iddia doğrulama, XAI, UI | `feature/vlm-grounding-xai` |
| Dilara Cömert | simülasyon, kestirim, değerlendirme | `feature/sim-estimation-eval` |

- Herkes kendi `feature/*` branch'inde ve kendi paketlerinde çalışır; `main`'e doğrudan push yok, yalnız Pull Request.
- Ortak dosyalar (`src/uavlm/interfaces/`, `docs/`, `README.md`, `pyproject.toml`, `uv.lock`) `interface/<konu>`
  branch'inde değişir ve üç onay gerekir. `messages.py` değişirse `ui/src/types/interfaces.ts` aynı PR'da güncellenir.
- Kod, tanımlayıcılar ve commit mesajları İngilizce; dokümanlar Türkçe. Model ağırlıkları, log, veri, PDF ve görsel commit edilmez.
