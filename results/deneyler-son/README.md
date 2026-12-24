# Zorunlu deneyler: son özet

Otomatik rapor çıktıları (`uv run python -m uavlm.xai.experiments report`). Tam uçuş logları repoda tutulmaz (`runs/`).

| Dosya | İçerik |
|---|---|
| `rapor.md`, `rapor.json` | S1 (84 uçuş: VLM'siz 42 + VLM'li 42), gerçek VLM'li S2 (36 uçuş, 3 seed), bu 120 uçuş üzerinden S7 |
| `s2_anahtar_kelime_10seed_rapor.md` | Ana S2 koşusu: anahtar kelimeli yorumlayıcı + enjekte iddia, 10 seed, 120 uçuş |

Sonuçlar: S1 EVET (9/42 → 42/42), S2 zarar azaldı (B2 10/50 → B3 0/50; gerçek VLM ile 3/15 → 0/15),
S7 kısmen (%91,9). Ayrıntı ve sınırlar: `src/uavlm/language/DURUM.md` Bölüm 0a.

S2'deki hedef kaydırma yalnız deney düzeneğindedir (`src/uavlm/xai/injection.py`), sistemde yoktur.
