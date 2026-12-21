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
Claude ile çalışıyorsan: Claude'u repo klasöründe aç, plan PDF'ini ver ve
"CLAUDE.md ve rol dokümanımı oku, Aşama 0'dan başlayalım" de.
