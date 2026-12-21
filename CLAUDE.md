# CLAUDE.md — bu repoda çalışan her Claude için talimatlar

## Proje
Robot Tasarımı ve Uygulamaları dersi: doğal dil görevli **sabit kanatlı İHA** için görsel-dil destekli otonom uçuş mimarisi.
Görev metni → dondurulmuş VLM (Qwen 3.5) + yapılandırılmış CoT → alt hedefler ve iddialar → iddia doğrulama →
rota adayları (3B Dubins, kinodinamik arama, optimizasyon) → risk-duyarlı seçim (kural → CVaR-PPO) → NMPC → 6DOF simülasyon.
Sonunda rüzgâr, gecikme ve model belirsizliği altında karşılaştırmalı deneyler ve XAI raporlanır.

Ekip: Recep Kaan Karaman, Berra Akman, Dilara Cömert. Ana plan: `IHA_VLM_Proje_Plani.pdf` (repoda yok, kullanıcı sana verir).

## Gizlilik
Mimari, hocanın yayımlanmamış tez çalışmasına dayanıyor. Repo private kalır.
Hocanın materyali (PDF, görsel) ve plan PDF'i **commit edilmez**, dış servislere gönderilmez.

## Önce: kimin için çalışıyorsun?
Mevcut branch'e bak (`git branch --show-current`). Branch adı önekiyle eşleşir:

| Branch öneki | Kişi | Rol dokümanı | Değiştirebileceği yerler |
|---|---|---|---|
| `feature/planning-control-rl` | Recep Kaan Karaman | `docs/roles/recep.md` | `src/uavlm/planning/`, `selection/`, `control/`, `learning/`, `tests/planning_control_rl/`, `requirements/planning.txt` |
| `feature/vlm-grounding-xai` | Berra Akman | `docs/roles/berra.md` | `src/uavlm/perception/`, `language/`, `grounding/`, `xai/`, `configs/prompts/`, `ui/`, `docs/UI.md`, `tests/vlm_grounding_xai/`, `requirements/vlm.txt`, `requirements/server.txt` |
| `feature/sim-estimation-eval` | Dilara Cömert | `docs/roles/dilara.md` | `src/uavlm/sim/`, `estimation/`, `runtime/`, `eval/`, `configs/platform.yaml`, `configs/scenarios/`, `scripts/`, `tests/sim_estimation_eval/`, `requirements/sim.txt` |
| `interface/<konu>` | ortak (3 onay) | `docs/INTERFACES.md` | `src/uavlm/interfaces/`, `docs/`, `CLAUDE.md`, `README.md`, `pyproject.toml`, `requirements/base.txt`, `requirements/all.txt` |

Branch `main` ise: kod yazma, kullanıcıya hangi branch'e geçeceğini sor.
Rol dokümanını oku, sonra `docs/ARCHITECTURE.md` ve `docs/INTERFACES.md`'yi oku. Bu üçü işinin tanımı.

## Kesin kurallar
1. **Sadece kendi alanındaki dosyaları değiştir** (tablo). Başka birinin modülüne veya ortak dosyalara dokunma.
   Gerekiyorsa kullanıcıya söyle. Ortak değişiklik `interface/<konu>` branch'inde yapılır ve üç kişi onaylar.
2. **`main`'e doğrudan push yok.** Kendi branch'ine push, `main`'e sadece Pull Request.
3. **Arayüz isimleri birebir:** Mesaj ve modül isimleri, alanları, birimleri `docs/INTERFACES.md`'deki gibidir.
   Kendi modülün içinde istediğini yap, ama dışarı verdiğin ve dışarıdan aldığın şey bu sözleşmeye uymalı.
   Diğer modüller henüz yoksa sözleşmeye uyan **sahte (fake) girdi** ile çalış, gerçek modülü bekleme.
4. **Mimari kuralları** (hocanın mimarisinden, pazarlıksız):
   - Her çıktı `Header` taşır: kimlik, zaman damgası, hangi girdilerden üretildiği (`parent_ids`).
   - Simülatörün gerçek değerleri (`ground_truth`) sadece değerlendirmede kullanılır. Politika modülleri EKF tahmini kullanır.
   - Uçağa sadece komut kapısı (`CommandGate`) komut yazar. Geç veya başarısız çözümde loiter.
   - VLM'in serbest metni asla kumandaya gitmez. Sadece şemaya uyan, doğrulanmış iddialar planlamaya girer.
   - Elenen her aday rotanın ilk ihlal ettiği kısıt kaydedilir.
5. Her oturum başında `git fetch && git merge origin/main`. Haftalık entegrasyon testini bozma.
6. Kod, tanımlayıcılar ve commit mesajları **İngilizce**. Dokümanlar Türkçe. Python 3.10+, tip ipuçları zorunlu.
7. Model ağırlıkları, log, veri, PDF ve görsel commit edilmez (`.gitignore`).
8. Kapsam: kullanıcı istemeden büyük iskelet veya fazladan dosya üretme. Önce kısa plan sun, onay al.

## Durum
- Arayüz kodu `main`'de hazır: `src/uavlm/interfaces/` (`messages.py`, `modules.py`). `from uavlm.interfaces import ...` ile kullan.
- Kurulum (repo kökünden): `python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip && pip install -r requirements/<dosya>.txt`
  Dosyalar: Recep `planning.txt`, Berra `vlm.txt` (+ `server.txt` canlı ekran için), Dilara `sim.txt`, entegrasyon `all.txt`. Hepsi `base.txt`'yi içerir.
  Yeni paket gerekirse kendi dosyana alt sınırla ekle (`paket>=X.Y`); `base.txt` ortak dosyadır.
  Pip dışı kurulumlar: acados (Recep, kaynaktan), Gazebo + ArduPilot SITL (Dilara, sistem kurulumu), vLLM sadece Linux + CUDA.
- Görev ekranı (UI) `ui/` altında: React 19 + TypeScript + Vite (`cd ui && npm install && npm run dev`), şimdilik sahte veriyle çalışıyor. Hangi panelin hangi mesajı okuduğu ve gerçek veriye bağlama planı: `docs/UI.md`.
  Senin modülünün çıktısı ekranda görünüyorsa (tabloya bak) alan isimlerini bozma; ekran bu isimlerle okuyacak.
  `messages.py` değişirse TypeScript karşılığı `ui/src/types/interfaces.ts` de aynı `interface/*` PR'ında güncellenir.
- Teknoloji: Python 3.10+ (modüller), React + TypeScript + Vite (ekran), ileride FastAPI + WebSocket (canlı veri).
- Kendi paketini (`src/uavlm/<paket>/`) kendin oluşturursun. Sınıfların `modules.py`'deki protokolleri sağlamalı.
  Kendi testlerini `tests/<alanın>/` altına yaz. Diğer modüller yokken sözleşmeye uyan sahte veri kullan.
