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
- Ana plan: `IHA_VLM_Proje_Plani.pdf` (repoda yok, grup içinde paylaşılıyor)

## Başlarken
```bash
git clone https://github.com/berraakman/iha-vlm-ucus.git
cd iha-vlm-ucus
git checkout feature/<kendi-branch'in>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements/<planning|vlm|sim|all>.txt   # rolüne göre
```
### Kendi bilgisayarında çalıştırma (macOS / Windows, sunucu gerekmez)
1. Python 3.10+ ve [Ollama](https://ollama.com/download) kur, sonra modeli indir: `ollama pull gemma4:12b`
   (12B için ~10 GB boş bellek gerekir; daha az bellekte `gemma4:e4b`).
2. Sanal ortam ve paketler:
   - macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`
   - Windows (PowerShell): `py -m venv .venv` ve `.venv\Scripts\Activate.ps1`
   - Sonra: `python -m pip install --upgrade pip` ve `pip install -r requirements/vlm.txt -r requirements/sim.txt`
3. Dene:
   ```bash
   pytest -q tests/vlm_grounding_xai tests/sim_estimation_eval          # model gerektirmez
   python scripts/run_mission.py --scenario configs/scenarios/depo_gozlem.yaml --method VLM-P1
   python scripts/view.py                                               # http://127.0.0.1:8765
   ```
Model bilgisayardaki Ollama'dan çalışır (`localhost:11434`). Başka bir makinedeki Ollama'yı kullanmak için
`OLLAMA_HOST` (Windows: `$env:OLLAMA_HOST="http://<adres>:11434"`), farklı model için `UAVLM_MODEL` ayarla.

Claude ile çalışıyorsan: Claude'u repo klasöründe aç, plan PDF'ini ver ve
"CLAUDE.md ve rol dokümanımı oku, Aşama 0'dan başlayalım" de.
