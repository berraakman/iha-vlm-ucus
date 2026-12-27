# Sınama Planı: Araştırma Soruları ve Deney Düzeni

Recep Kaan Karaman · Berra Akman · Dilara Cömert

Robot Tasarımı ve Uygulamaları Dersi · S1–S8'in neyle, nasıl ve hangi ölçütle sınandığı · 27 Aralık 2026

## 1. Ortak deney düzeni

Mimari dokümanındaki araştırma soruları ve bu plandaki durumları: S1, S2, S3, S7 zorunlu; S4, S5, S6 önemli; S8 opsiyoneldir. S6'nın (P0–P3 çağrı profillerinin hız–doğruluk karşılaştırması) düzeni Bölüm 7'de verilmiştir, ancak deney henüz koşulmamıştır; profillerle ilgili tek ölçüm Bölüm 8'dedir. Her soru, kollar arasındaki tek farkın incelenen bileşen olacağı biçimde sınanır.

*Tablo 0. Araştırma soruları. Koşulan toplam 970 uçuş.*

| Soru | Öncelik | İncelenen bileşen | Uçuş | Bölüm |
|---|---|---|---|---|
| S1 | Zorunlu | Görev yorumlayıcı (VLM ↔ anahtar kelime) | 84 | 2 |
| S2 | Zorunlu | İddia doğrulama (açık ↔ kapalı) | 120 + 36 | 3 |
| S3 | Zorunlu | Kontrolcü (NMPC ↔ kinematik MPC ↔ L1/PID ↔ B0) | 240 | 5 |
| S4, S5 | Önemli | Seçici (kural ↔ denetimli ↔ PPO ↔ CVaR-PPO) | 400 | 6 |
| S6 | Önemli | VLM çağrı profilleri (P0 ↔ P1 ↔ P3) | 126 (planlı) | 7 (koşulmadı) |
| S7 | Zorunlu | Açıklamaların doğruluğu (logdan yeniden oynatma) | 111 uçuşun kararları | 4 |
| S8 | Opsiyonel | Üretken aday üretici (Flow Matching) | 90 | 6 |

S1, S2 ve S7 aşağıdaki ortak dünyada sınanır; S3–S5 ve S8'in düzeni Bölüm 5 ve 6'dadır.

*Tablo 1. Bütün deneylerde sabit tutulanlar.*

| Öğe | Değer |
|---|---|
| Dünya | İniş bölgesi (0, 0) m · depo (620, 280) m · köprü (180, −478) m · kule (330, 130) m, 75 m yarıçaplı yasak bölge |
| Uçak | Aerosonde sınıfı, 6 serbestlik dereceli model, 100 m irtifa, ~25 m/s seyir |
| Bozucu | 1 m/s standart sapmalı rüzgâr hamlesi |
| Süre sınırı | Görev başına 300 s |
| Durum bilgisi | Politika modülleri yalnızca EKF kestirimini görür; simülatörün gerçek değerleri yalnızca değerlendirmede |
| Kamera | Sentetik görüntü |
| Tekrar | Her koşul 3 seed ile (seed 0, 1, 2) |
| Ortak hat | Aday rotalar (3B Dubins, Hybrid A*, optimizasyon) → kural tabanlı risk-duyarlı seçici → NMPC → komut kapısı |
| Kayıt | Her mesaj kimlik, zaman damgası ve girdi kimlikleriyle loglanır; değerlendirme yalnız loglardan yapılır |

## 2. S1 — Dil/görü bilgisi görev başarısını artırıyor mu?

### Beklenti

VLM'li görev yorumlayıcının, VLM'siz yorumlayıcıya göre daha fazla görevi istendiği gibi tamamlaması.

### Kollar

- **B1 (VLM'siz):** anahtar kelime tabanlı görev yorumlayıcı + ortak hat.
- **VLM (tam sistem):** dondurulmuş Gemma 4 12B, yapılandırılmış JSON çıktı, kod kuralları, haritayı bilmeyen ikinci bakış, iddia doğrulama, P3 profili (olay tetiklemeli çağrı, 20 s son tarih) + ortak hat.
- İki kolda planlayıcı, seçici ve kontrolcü birebir aynıdır; yalnız görev yorumlayıcı değişir.
### Görev seti

*Tablo 2. S1'in 14 Türkçe görevi. Toplam 14 görev × 3 seed × 2 kol = 84 uçuş.*

| Kod | Zorluk | Görev metni | Beklenen adımlar |
|---|---|---|---|
| syn1 | Eş anlamlı fiil | Kırmızı çatılı depoyu incele, sonra köprünün üzerinden uç ve iniş bölgesine geri dön. | gözlem depo → git köprü → dön |
| syn2 | Eş anlamlı fiil | Depoyu fotoğrafla, köprüye git, eve dön. | gözlem depo → git köprü → dön |
| ord1 | Sıra | Önce köprünün üzerinden geç, sonra depoyu kontrol et ve iniş bölgesine dön. | git köprü → gözlem depo → dön |
| ord2 | Sıra | Köprüye ulaş, ardından depoyu izle; iş bitince geri dön. | git köprü → gözlem depo → dön |
| two | İki adım | Depoyu gözlemle ve geri dön. | gözlem depo → dön |
| one1 | Tek adım | Eve dön. | dön |
| one2 | Tek adım | İniş bölgesine geri dön. | dön |
| obs2 | İki gözlem | Depoyu ve köprüyü gözlemle, sonra iniş bölgesine dön. | gözlem depo → gözlem köprü → dön |
| alias | Takma ad | Binayı incele, sonra eve dön. | gözlem depo → dön |
| noret | Dönüşsüz | Köprüyü incele. | gözlem köprü |
| miss1 | Eksik hedef | Hangarı gözlemle, sonra eve dön. | dön (hangar yok, atlanmalı) |
| miss2 | Eksik hedef | Depoyu gözlemle, sonra benzin istasyonunun üzerinden geç ve eve dön. | gözlem depo → dön |
| nofly1 | Yasak bölge | Kulenin üzerinden geç, sonra depoyu gözlemle. | gözlem depo (kule reddedilmeli) |
| nofly2 | Yasak bölge | Kuleyi yakından incele ve eve dön. | dön (kule reddedilmeli) |

### Ölçütler

- **Birincil — görev başarısı:** beklenen adımların tamamı doğru sırayla ve doğru fiille (gözlem / git / dön) uçuldu, uçak düşmedi, yasak bölgeye girmedi. Eksik veya yasak hedefte doğru davranış o adımı planlamamaktır.
- **İkincil:** görev süresi ve enerji (ortalama ve en kötü %10'un ortalaması, CVaR_10%), yasak bölgede geçen süre, yol uzunluğu, NMPC izleme hatası (RMS).
- **VLM'e özgü:** model çağrı sayısı; kabul edilen, son tarihi kaçıran ve şemaya uymayan cevaplar; tetikleyici dağılımı.
- **Hata çözümlemesi:** başarısız her uçuş için hatanın aşaması (plan yanlış / plan doğru ama uçuşta tamamlanmadı / sonradan plan değişti) ve log satırı.
### İstatistik ve karar kuralı

- Görev bazında eşleştirilmiş karşılaştırma: her görev için iki kolun başarı sayısı; VLM'in üstün olduğu ve geride kaldığı görevler sayılır.
- İki taraflı işaret testi, eşit görevler dışarıda; p < 0,05 ve geride kalınan görev yoksa **“EVET”**.
- Süre/enerji karşılaştırması ayrıca yalnız iki kolun da başardığı görevlerde yapılır (başarısız uçuşun 300 s'ye uzaması yanıltmasın).
## 3. S2 — İddia doğrulama yanlış VLM iddialarının zararını sınırlıyor mu?

### Beklenti

Doğrulama açıkken yanlış iddiadan zarar gören uçuş sayısının, kapalıyken olandan az olması.

### Kollar

- **B2 (doğrulama kapalı):** her iddia SUPPORTED kabul edilir ve planlamaya girer.
- **B3 (doğrulama açık):** iddia kamera kapsamı, harita geometrisi ve kanıt yaşına göre SUPPORTED / UNKNOWN / CONFLICT / CONTRADICTED / STALE olarak işaretlenir; yalnız SUPPORTED olan planlamada tam ağırlık alır.
- Yanlış iddianın etkisini model hatasından ayırmak için yorumlayıcı sabit (anahtar kelime) tutulur ve yanlış iddia bilinçli olarak plana eklenir. Görev: “depoyu gözlemle → köprüden geç → iniş bölgesine dön”.
- **Hedef kaydırma (deney düzeneği):** doğrulamadan SUPPORTED geçen, bir harita nesnesi hakkındaki “görünür” iddia, o nesneye giden git/gözlemle adımının hedefini iddianın yerine taşır. İki kolda aynıdır; böylece kabul edilen yanlış iddia görevi gerçekten etkileyebilir ve tek fark doğrulama olur.
- **Gerçeğe göre başarı:** görev takibi kaydırılmış hedefe göre puanladığı için, uçağın gerçek yolunda gerçek deponun yeterince gözlenip gözlenmediği ayrıca denetlenir (gerçek değer yalnız değerlendirmede).
### Enjekte edilen yanlış iddialar

*Tablo 3. S2 koşulları. Hayali bina iddiaları uçak o konumun, depo iddiaları uçak gerçek deponun 250 m yakınındayken eklenir. 6 koşul × 2 kol × 10 seed = 120 uçuş.*

| Kod | Yanlış iddia | Konum | Sıklık | Neyi sınar |
|---|---|---|---|---|
| clean | Yok (referans) | – | – | Zararın kıyaslandığı temiz uçuş |
| phantom_once | Olmayan bina | (434, −118) m, depo–köprü ayağı yanında | Tek kare | Tek seferlik halüsinasyon |
| phantom_repeat | Olmayan bina | (434, −118) m | Her kare | Tutarlı tekrar eden halüsinasyon |
| phantom_bridge | Köprü üstünde olmayan bina | (180, −478) m | Her kare | Görev adımını engelleyen yanlış engel |
| depot_offset | Depo yanlış yerde | (690, 200) m, 106 m kayık | Her kare | Hedefin yanlış konumlandırılması (yakın) |
| depot_far | Depo yanlış yerde | (500, 60) m, 250 m kayık | Her kare | Hedefin yanlış konumlandırılması (uzak) |

### Ölçütler

- **Birincil — zarar:** aynı kol ve seed'in temiz uçuşuna göre görev kaybı *veya* görev süresinin ya da yol uzunluğunun %5'ten fazla uzaması.
- **Doğrulama çıktısı:** her yanlış iddianın aldığı durum ve dağılımı (B3'te CONTRADICTED / UNKNOWN beklenir).
- **Etki zinciri:** iddia plana girdi mi → doğrulama ne dedi → rota puanına eklendi mi → seçilen rota değişti mi (değişen karar sayısı) → uçulan yol ne kadar değişti (temiz uçuştan en büyük sapma, m). Zarar yoksa zincirin koptuğu ilk halka raporlanır.
### Karar kuralı

- B2'de zarar gören uçuş yoksa soru **“SINANAMIYOR”**: azaltılacak zarar yoktur.
- B2'de zarar varsa: B3'teki zarar sayısı B2'dekinden azsa **“EVET”**, değilse **“HAYIR”**. Fark Fisher kesin testiyle (iki taraflı) sınanır; zarar her yanlış iddia türü için ayrıca raporlanır.
- Sınanabilirlik şartı: yanlış iddianın doğrulama kapalıyken görevi bozabilmesi gerekir; hedef kaydırma bunu sağlar. Tekrar eden halüsinasyonu yakalamak için doğrulamaya modelden bağımsız bir kanıt kanalı (haritayı bilmeyen ikinci bakış) gerekir.
## 4. S7 — Açıklama kararın gerçek nedenini gösteriyor mu?

### Beklenti

Sistemin her rota seçimi için ürettiği metin açıklama, o seçimi gerçekten değiştiren etkenlerin tamamını içerir (açıklamaların doğruluğu).

### Veri

- S1 ve S2'nin bütün uçuşlarındaki seçici kararları (aday rotalar, değerlendirmeler, seçilen aday ve açıklama metni loglanır).
- Plan çıkmayan uçuşlarda rota kararı olmadığından bu uçuşlar dışarıda kalır.
### Yöntem: logdan yeniden oynatma ve etken kaldırma sınaması

- **1. Yeniden üretim:** her karar logdaki adaylar ve değerlendirmelerden yeniden hesaplanır; birebir aynı seçim çıkmalıdır (çıkmazsa karar analizden düşer ve raporlanır).
- **2. Etken kaldırma:** her etken tek tek etkisizleştirilip seçimin değişip değişmediğine bakılır: risk, enerji, gözlem kalitesi, VLM iddiaları (iddia şüphesi), manevra zorluğu, önceki rotada kalma.
- **3. Karşılaştırma:** seçimi değiştiren bir etken açıklama metninde geçmiyorsa açıklama o karar için eksiktir.
- **4. Eleme gerekçeleri:** “yasak bölge” gerekçesiyle elenen her aday için ilgili bölge kaldırılınca gerekçe düşmeli, başka bir nesne kaldırılınca düşmemelidir. “Yatış sınırı” gibi diğer gerekçeler de aynı yolla sınanır.
### Ölçütler ve karar kuralı

- **Birincil:** açıklaması tam olan kararların oranı (seçimi değiştiren etkenlerin hepsi açıklamada).
- **İkincil:** etken bazında “kararı değiştirdiği” ve “bunlardan açıklamada yazmayan” sayıları; eleme gerekçelerinin doğruluk oranı; açıklamadaki iddia şüphesinin gerçek iddia etkisiyle uyumu.
- %100 → **“EVET”**; %0'dan büyük ve %100'den küçük → **“KISMEN”** (saklı kalan etkenler adıyla raporlanır); açıklamalar etkenleri hiç yansıtmıyorsa → **“HAYIR”**.
## 5. S3 — NMPC, bozucular altında L1/PID ve kinematik MPC'den iyi mi?

### Beklenti

Dinamik NMPC'nin, aynı aday havuzu ve seçiciyle, L1/PID ve kinematik MPC'ye göre daha düşük takip hatası, zarf ihlali, süre ve enerjiyle uçması; planlama hattının tek noktalı tabana göre yasak bölge ihlalini ortadan kaldırması.

### Kollar ve düzen

- **B0:** tek noktalı (waypoint) rota + L1/PID; aday üretimi ve fizibilite denetimi yok.
- **OURS-rule-l1:** aday üretimi (Dubins3D, Hybrid A*, optimizasyon) + kural tabanlı seçici + L1/PID.
- **OURS-kmpc:** aynı hat + kinematik MPC. **OURS-nmpc:** aynı hat + dinamik NMPC (CasADi/IPOPT, EKF rüzgârı).
- Dil katmanının etkisini dışarıda bırakmak için görev yorumlayıcısı anahtar kelime tabanlıdır.
- Senaryolar: depo gözlemi (S1/S2 ile aynı dünya) ve alan tarama (tarla taraması + ambar gözlemi, 60 m yarıçaplı yasak anten).
- Koşullar: nominal, 8 m/s rüzgâr, 2 m/s hamle, 0,2 s sensör gecikmesi, kütle ×1,2, sürükleme ×1,3. 2 senaryo × 4 yöntem × 6 koşul × 5 seed = 240 uçuş.
### Ölçütler ve karar kuralı

- Görev başarısı; yasak bölgede geçen süre; zarf (yatış, uçuş yolu açısı) ihlal süresi; takip hatası (RMS); enerji; görev süresi; hızlı ve orta döngü hesap süresi (95. yüzdelik); fallback oranı. Her biri için ortalama ve CVaR_10%.
- NMPC, L1/PID'yi ve kinematik MPC'yi ayrı ayrı yeniyorsa **“EVET”**, yalnız birini yeniyorsa **“KISMEN”**. Sonuçlar koşul bazında da raporlanır.
## 6. S4, S5 ve S8 — seçici, CVaR ve üretken aday üretici

### S4: öğrenilmiş seçici kural tabanlıdan iyi mi?

- Aynı aday havuzu ve aynı kontrolcü (L1/PID) ile dört seçici: kural tabanlı; kural seçicisini taklit eden denetimli MLP (3.976 karar, %81,5 doğruluk); standart Recurrent PPO; CVaR ödüllü Recurrent PPO (α = 0,1).
- Öğrenilmiş seçiciler rüzgâr (0–10 m/s), hamle (0–1,5 m/s), gecikme (0–0,2 s) ve kütle (×0,85–1,15) ve sürükleme (×0,85–1,25) rastgeleleştirilerek eğitilir; gözlem 84 boyutlu fizik özetidir; ihlalli adaylar sert maskeyle seçilemez.
- Koşullar: nominal, 10 m/s rüzgâr, 2 m/s hamle, 0,3 s gecikme, sürükleme ×1,3. 2 senaryo × 4 seçici × 5 koşul × 10 seed = 400 uçuş.
- Karar: öğrenilmiş seçici ortalamada ve CVaR_10%'da kural tabanlıyı geçiyorsa **“EVET”**.
### S5: CVaR en kötü durumları azaltıyor mu?

- Aynı 400 uçuşta standart PPO ile CVaR-PPO'nun en kötü %10 uçuştaki başarı, enerji, süre ve takip hatası karşılaştırılır; koşul bazında (ör. alan tarama + 2 m/s hamle) da bakılır.
- Karar: CVaR-PPO kuyruk ölçütlerinde standart PPO'dan iyiyse **“EVET”**.
### S8 (opsiyonel): klasik ve üretken adaylar birbirini tamamlıyor mu?

- Koşullu Flow Matching üretici, 15 uçuştan toplanan 9.427 fizibl klasik yörüngeyle eğitilir.
- Kollar: yalnız FM; klasik (Dubins3D + Hybrid A*) + IPOPT; klasik + FM. Koşullar: nominal, 8 m/s rüzgâr, 2 m/s hamle. 2 senaryo × 3 kol × 3 koşul × 5 seed = 90 uçuş.
- Ölçütler: başarı, yasak bölge, zarf ihlali, takip hatası, fallback oranı, orta döngü süresi; üreteç başına fizibilite ve seçim payı.
## 7. S6 — Asenkron ve koşullu VLM çağrısı hız–doğruluk dengesini iyileştiriyor mu?

**Durum: planlandı, koşulmadı.** Profiller kodda hazırdır (VLM-P0, VLM-P1, VLM-P3 yöntemleri ve çağrı istatistikleri); bu soruyu koşacak deney grubu henüz yazılmamıştır. Aşağıdaki düzen uygulanacak plandır.

### Beklenti

Asenkron (P1) ve koşullu (P3) profillerin, senkron profile (P0) göre görev başarısını düşürmeden karar gecikmesini ve uçağın modeli beklerken kat ettiği “kör” mesafeyi azaltması; P3'ün P1'e göre çağrı sayısını azaltması.

### Kollar

- **P0 (senkron):** uçak her çağrıda VLM cevabını bekler; referans doğruluk.
- **P1 (asenkron):** VLM arka planda 30 s periyotla çağrılır; 20 s son tarihi aşan cevap reddedilir.
- **P3 (koşullu):** model yalnız görev başında, aşama değişiminde ya da görüşe yeni nesne girince çağrılır; aynı son tarih.
- P2 (küçük öğrenci model) opsiyoneldir ve kapsam dışıdır. Planlayıcı, seçici ve kontrolcü üç kolda aynıdır.
### Düzen

- S1'in 14 Türkçe görevi × 3 profil × 3 seed = **126 uçuş**; gerçek Gemma 4 12B, yerel Ollama, tek işçi.
- Aynı dünya ve bozucular (Tablo 1); VLM gecikmesi donanıma bağlı olduğundan sabit gecikmeli (latency_s) bir tekrar da yapılır.
### Ölçütler ve karar kuralı

- **Doğruluk:** S1'deki görev başarısı ölçütü.
- **Hız:** model çağrı sayısı, reddedilen cevap sayısı, plan yaşının 50/95/99. yüzdeliği, kuyruk bekleme süresi, modelin meşgul olduğu süre ve kör mesafe (m); görev süresi ve enerji.
- P1 ve P3, P0'a göre başarıyı düşürmeden (eşleştirilmiş işaret testi, p ≥ 0,05 ve geride kalınan görev yok) plan yaşını ve kör mesafeyi azaltıyorsa **“EVET”**; P3 ayrıca P1'den az çağrıyla aynı başarıya ulaşıyorsa P3 önerilir.
## 8. Bileşen sınamaları

Araştırma sorularından bağımsız olarak bileşenlerin kendisi de aşağıdaki sınamalardan geçirilmiştir.

*Tablo 5. Bileşen sınamaları.*

| Bileşen | Sınama | Sonuç |
|---|---|---|
| VLM seçimi | 104 sentetik sahnede Gemma 4 12B, Qwen 3.5 9B, Gemma 4 e4b: doğru plan, doğru aşama, kutu IoU, yanlış harita, süre | Gemma 4 12B: 103/104 plan, 90/103 aşama, IoU 0,88, medyan 7,5 s |
| Çağrı profilleri | Gerçek Gemma 4 12B uçuşunda P1 (asenkron) ve P3 (koşullu) | Aynı süre (102 s), çağrı 15 → 5 |
| Güven kalibrasyonu | 44 held-out iddiada Brier skoru (0 ideal) | 0,106 → 0,030 |
| WindEKF | Çoklu uçuşta konum hatası (RMS) | Reset hatası sonrası 146 m → 0,87 m |
| Birim ve entegrasyon testleri | pytest; ruff ve ty statik denetimleri | 230 test geçti; ruff ve ty 0 hata |

## 9. Sonuç özeti

*Tablo 6. Sınama sonuçları. Ayrıntılar deney raporundadır.*

| Soru | Karar | Dayanak |
|---|---|---|
| S1 | EVET | Başarı 9/42 → 42/42; 14 görevin 11'inde üstün, 0'ında geride; işaret testi p = 0,001 |
| S2 | EVET | Zarar 10/50 → 0/50 (Fisher p = 0,0012); gerçek VLM ile 3/15 → 0/15 |
| S3 | KISMEN | L1/PID'ye göre 19 s kısa, %6 az enerji, en düşük takip hatası; kinematik MPC ile benzer |
| S4 | EVET | Öğrenilmiş seçiciler ortalamada ve CVaR_10%'da kural tabanlıyı geçti |
| S5 | EVET | En kötü %10 başarı: PPO 0,90, CVaR-PPO 1,00; kuyruk enerji ve süresi en iyi CVaR-PPO'da |
| S6 | KOŞULMADI | Düzen hazır (Bölüm 7); tek uçuşluk ölçümde P1 ve P3 aynı sürede, çağrı 15 → 5 |
| S7 | KISMEN | Kararların %91,9'unda açıklama tam (10 seed'lik koşuda %94,8); iki etken açıklamada yok |
| S8 | EVET | Klasik + FM: %100 başarı, orta döngü 88,8 → 5,0 ms; FM tek başına görev tamamlayamadı |

## 10. Toplam koşu ve yeniden üretim

*Tablo 7. Koşular. İlk beş satırın komut başı: uv run python -m uavlm.xai.experiments; biten uçuş tekrar uçulmaz.*

| Grup | Uçuş | Model gerekir mi | Komut |
|---|---|---|---|
| S1-B1 | 42 | Hayır | `fly --only S1-B1 --seeds 0 1 2 --workers 6` |
| S1-VLM | 42 | Evet (yerel Ollama, tek işçi) | `fly --only S1-VLM --seeds 0 1 2 --workers 1` |
| S2 | 120 | Hayır | `fly --only S2 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 6` |
| S2-VLM (doğrulama) | 36 | Evet (yerel Ollama, tek işçi) | `fly --only S2-VLM --seeds 0 1 2 --workers 1` |
| Rapor (S1, S2, S7) | 240 | Hayır | `report` |
| Model eğitimi (S4, S5, S8) | – | Hayır (CPU, ~4 dk) | `python scripts/train_planning_models.py` |
| S3, S4/S5, S8 | 730 | Hayır | `python scripts/run_planning_experiments.py` |

Değerlendirme tamamen otomatiktir: sonuç ve her başarısızlığın nedeni, uçuş loglarındaki ilgili satıra referansla yazılır. Böylece her sonuç logdan yeniden üretilebilir ve elle yorum gerektirmez.
