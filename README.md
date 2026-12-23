# iha-vlm-ucus

Doğal dil görevli sabit kanatlı İHA için görsel-dil destekli otonom uçuş mimarisi
(Robot Tasarımı ve Uygulamaları dersi). **Private, grup içi.**

| Kişi | Rol | Branch |
|---|---|---|
| Recep Kaan Karaman | Planlama, NMPC, RL | `feature/planning-control-rl` |
| Berra Akman | VLM (Qwen 3.5, frozen), iddia doğrulama, XAI | `feature/vlm-grounding-xai` |
| Dilara Cömert | Simülasyon, durum kestirimi, deney | `feature/sim-estimation-eval` |

## Dokümanlar
- `CLAUDE.md`: kurallar (Claude da insan da uyar)
- `docs/ARCHITECTURE.md`: modüller, veri akışı, aşamalar
- `docs/INTERFACES.md`: modüller arası sözleşme (isimler, alanlar, birimler)
- `docs/roles/<kişi>.md`: kişi başına görevler, girdi/çıktılar, bitti listesi
- `docs/UI.md`: görev ekranı; hangi panel hangi mesajı gösteriyor
- `src/uavlm/interfaces/`: arayüz kodu (mesajlar + modül imzaları)
- `ui/`: görev ekranı (React + TypeScript + Vite). `cd ui && npm install && npm run dev`, sahte veriyle çalışır
- `scripts/README.md`: simülasyon, deney ve görüntüleyici komutları; kendi modülünü döngüye bağlama
- Ana plan: `IHA_VLM_Proje_Plani.pdf` (repoda yok, grup içinde paylaşılıyor)

## Durum
| Aşama | Ne çalışıyor |
|---|---|
| 0–1 | 6DOF simülatör (Aerosonde sınıfı, rüzgâr/hamle, gecikmeli sensörler, gimbal kamera), EKF, baseline B0. Uçak elle verilen noktalardan sınır ihlali olmadan geçiyor |
| 2–3 | Bozucular (rüzgâr, gecikme, kütle/sürükleme, bulut), komut kapısı (geç/başarısız çözümde loiter), ana döngü + görev takibi; doğal dil görevle uçtan uca uçuş (sahte yorumlayıcıyla `B0+fake-perception`, gerçek VLM ile `VLM-P*`) |
| VLM ve doğrulama | Dondurulmuş VLM (Gemma 4 12B, Ollama) + kod kuralları → alt hedefler ve iddialar; kamera kapsamı (M02), 5 durumlu iddia doğrulama (M06), çağrı profilleri P0/P1/P3 (M16), karar izi ve karşı-olgusal analiz (M17–M18). Yöntemler: `VLM-P0`, `VLM-P1`, `VLM-P3`, `VLM-P1-no-grounding`. Ayrıntı: `src/uavlm/language/DURUM.md` |
| Planlama / NMPC / RL | 3B Dubins + Hybrid A\* + CasADi optimizasyon + S8 Conditional Flow Matching (M08–M09), yasak bölge ve zarf fizibilite filtresi (M10), kural tabanlı + Supervised/RecurrentPPO/CVaR-PPO seçici (M11), sınırlı süpervizör (M12–M13), CasADi dinamik NMPC & kinematik MPC (M14). Yöntemler: `B1`, `OURS`, `OURS-rule-l1`, `OURS-kmpc`, `OURS-nmpc`, `OURS-supervised`, `OURS-ppo`, `OURS-cvar-ppo`, `OURS-s8-fm`. Rapor: `docs/reports/planning_control_rl.md` |
| 4–5 (altyapı) | Adım adım sürülebilen döngü (RL ortamı için), yöntem × koşul × seed deney koşucusu, 6 metrik + CVaR, tablolar ve grafikler |

Modüller `uavlm.eval.methods.register_method` ile bağlanır (VLM ve planlama/NMPC/RL yöntemleri bağlı); ayrıntı `scripts/README.md`'de.

## Simülasyon ve deneyler
```bash
uv sync
uv run python scripts/run_mission.py --wind 8 --gust 1 --delay 0.1             # tek görev -> runs/<id>/
uv run python scripts/run_experiments.py configs/scenarios/matrices/smoke.yaml # haftalık entegrasyon (~10 s)
uv run python scripts/run_experiments.py configs/scenarios/matrices/full.yaml  # tam deney matrisi
uv run python scripts/view.py                                                  # görüntüleyici: http://127.0.0.1:8765
uv run pytest tests/sim_estimation_eval
```
Görüntüleyici sadece bu bilgisayarda çalışır (127.0.0.1): uçuşları tekrar oynatır (harita, kamera, görev adımları,
iddialar, göstergeler, olay kaydı), deney tablolarını/grafiklerini gösterir ve arayüzden yeni uçuş başlatır.
Her uçuşun karar izi `runs/<id>/trace.jsonl`'dadır (`docs/UI.md`'deki format); görev ekranı da bunu oynatacak.
`runs/` commit edilmez.

## Başlarken
```bash
git clone https://github.com/berraakman/iha-vlm-ucus.git
cd iha-vlm-ucus
git checkout feature/<kendi-branch'in>
uv sync
```

### Kod Kalitesi & Doğrulama
```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```

### Kendi bilgisayarında çalıştırma (macOS / Windows, sunucu gerekmez)
1. [uv](https://docs.astral.sh/uv/) (Python 3.13+ otomatik yönetilir) ve [Ollama](https://ollama.com/download) kur, sonra modeli indir: `ollama pull gemma4:12b`
   (12B için ~10 GB boş bellek gerekir; daha az bellekte `gemma4:e4b`).
2. Ortam ve paketler (tüm işletim sistemlerinde tek komut):
   ```bash
   uv sync
   ```
3. Dene:
   ```bash
   uv run pytest tests/vlm_grounding_xai tests/sim_estimation_eval      # model gerektirmez
   uv run python scripts/run_mission.py --scenario configs/scenarios/depo_gozlem.yaml --method VLM-P1
   uv run python scripts/view.py                                        # http://127.0.0.1:8765
   ```
Model bilgisayardaki Ollama'dan çalışır (`localhost:11434`). Başka bir makinedeki Ollama'yı kullanmak için
`OLLAMA_HOST` (Windows: `$env:OLLAMA_HOST="http://<adres>:11434"`), farklı model için `UAVLM_MODEL` ayarla.

Claude ile çalışıyorsan: Claude'u repo klasöründe aç, plan PDF'ini ver ve
"CLAUDE.md ve rol dokümanımı oku, Aşama 0'dan başlayalım" de.
