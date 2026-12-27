# Doğal Dil Görevli Sabit Kanatlı İHA için Görsel-Dil Destekli Otonom Uçuş: Deney Sonuçları Raporu (S1–S8)

Recep Kaan Karaman · Berra Akman · Dilara Cömert

Robot Tasarımı ve Uygulamaları Dersi · Proje Raporu · 27 Aralık 2026

**Özet.** Türkçe doğal dil görevleri alan sabit kanatlı bir İHA için, dondurulmuş bir görsel-dil modelinin (VLM) ürettiği alt hedeflerin ve sahne iddialarının planlamaya katkısını, planlama ve kontrol katmanının bozucular altındaki başarımını ve sistemin açıklamalarının doğruluğunu inceledik. Dil/görü deneylerinde (S1, S2, S7) 240, planlama ve kontrol deneylerinde (S3–S5) 640 olmak üzere toplam 880 simülasyon uçuşu yapıldı; opsiyonel S8 ile birlikte toplam 970 uçuş. Uçuşların tamamı uçuş loglarından otomatik olarak değerlendirildi. **S1**'de aynı planlayıcı ve kontrolcü korunarak yalnızca görev yorumlayıcısı değiştirildiğinde, görevini istendiği gibi tamamlayan uçuş oranı anahtar kelime tabanlı yorumlayıcıda 9/42, VLM tabanlı yorumlayıcıda 42/42 oldu (14 görevin 11'inde VLM üstün, 0'inde geride; işaret testi p ≈ 0,001). **S2**'de kabul edilen hedef iddiasının görev hedefini kaydırdığı deney düzeneğinde, bilerek enjekte edilen yanlış iddialardan zarar gören uçuş sayısı doğrulama kapalıyken 10/50, açıkken 0/50 oldu (Fisher p = 0,0012); zararın tamamı depoyu 250 m yanlış yerde gösteren iddiadan geldi ve aynı sonuç yorumlayıcı olarak gerçek VLM kullanıldığında da tekrarlandı (3/15'e karşı 0/15). Doğrulama tek karelik ve haritayla çelişen yanlış iddiaları yakaladı, her karede tekrarlanan iddiayı ise kabul etti. **S7**'de rota seçimlerinin logdan birebir yeniden üretilmesiyle yapılan etkenlerin tek tek kaldırıldığı analizde, kararı değiştiren etkenlerin tamamı kararların %91,9'unun açıklamasında yer aldı; iki etken (önceki rotada kalma ve manevra zorluğu) açıklamalarda hiç görünmedi. **S3**'te planlama ve fizibilite hattı, tek noktalı (waypoint) tabana göre yasak bölge ihlalini 3,57 s'den 0'a, takip hatasını 5,16 m'den 1,28 m'ye indirdi; NMPC, L1/PID'ye göre görevi yaklaşık 19 s daha kısa ve %6 daha az enerjiyle tamamladı, kinematik MPC ile ise benzer başarım gösterdi. **S4**'te öğrenilmiş seçiciler kural tabanlı seçiciyi ortalama ve en kötü %10 ölçütlerinde geçti; **S5**'te standart PPO'nun en kötü %10 uçuşta başarı oranı 0,90'a düşerken CVaR-PPO 1,00'da kaldı. Opsiyonel **S8**'de klasik üreticilere eklenen Flow Matching üreticisi başarıyı koruyarak orta döngüyü 88,8 ms'den 5,0 ms'ye hızlandırdı. S6 (çağrı profilleri) koşulmamıştır (Bölüm 4.7); bileşen ölçümleri Bölüm 4.8'dedir.

## 1. Giriş

Doğal dilde verilen bir görevin (“Kırmızı çatılı depoyu gözlemle, sonra köprünün üzerinden geçip iniş bölgesine dön.”) güvenli bir uçuşa dönüştürülmesi; görevin adımlara ayrılmasını, sahnede görülenlerin denetlenebilir iddialara çevrilmesini ve bu iddiaların fiziksel kısıtlar altında planlanan rotaya kontrollü biçimde aktarılmasını gerektirir. Çalışmada VLM bir “öğretmen” olarak konumlanır: serbest metni hiçbir zaman kumandaya ulaşmaz; yalnızca şemaya uyan ve doğrulanan çıktısı planlamaya girer. Bu rapor mimari dokümanındaki şu araştırma sorularını ele alır:

- **S1.** Dil/görü bilgisi görev başarısını artırıyor mu?
- **S2.** İddia doğrulama, yanlış VLM iddialarının zararını sınırlıyor mu?
- **S3.** NMPC, rüzgâr, hamle, gecikme ve model belirsizliği altında L1/PID ve kinematik MPC'den daha iyi mi?
- **S4.** Öğrenilmiş seçici, aynı aday havuzunda kural tabanlı seçiciden daha iyi mi?
- **S5.** CVaR amaçlı eğitim en kötü durumları azaltıyor mu?
- **S6.** Asenkron ve koşullu VLM çağrısı hız–doğruluk dengesini iyileştiriyor mu? *(koşulmadı)*
- **S7.** Sistemin ürettiği açıklama, kararın gerçek nedenini gösteriyor mu?
- **S8.** Üretken (Flow Matching) aday üretici klasik üreticileri tamamlıyor mu? *(opsiyonel)*

Mimari dokümanındaki S6 (asenkron/küçük VLM profillerinin hız–doğruluk karşılaştırması) deney olarak koşulmamıştır; sistem yalnız P3 (koşullu çağrı) profiliyle çalıştırılmıştır. Opsiyonel S8 (üretken aday üretici) Bölüm 4.6'da verilir; S6'nın durumu Bölüm 4.7'de, bileşen düzeyindeki ölçümler (model seçimi, P1–P3 karşılaştırması, kalibrasyon, durum kestirimi) Bölüm 4.8'dedir.

## 2. Sistem

Hat dört katmandan oluşur. *(i) Sahne yorumlayıcı:* Gemma 4 12B (4-bit, ağırlıkları dondurulmuş) yerel Ollama üzerinden çalışır; görev metni, kamera karesi ve harita listesinden yapılandırılmış bir JSON çıktısı (alt hedefler, nesne iddiaları ve 0–1000 normalize kutular, belirsizlik notları) üretir. Kod tarafındaki kurallar şemaya uymayan, yasak bölgeyi hedefleyen, görevin fiilini değiştiren ya da görevde adı geçmeyen hedefe yönelen adımları reddeder veya düzeltir; uçuş aşaması modelden değil koddan hesaplanır. Haritayı bilmeyen ayrı bir “ikinci bakış” çağrısı nesneleri yeniden kontrol eder. Model, P3 profiliyle yalnızca tetikleyici olaylarda (yeni görev, hedefin görüş alanına girmesi vb.) çağrılır ve 20 saniyeden geç gelen cevap reddedilir. *(ii) İddia doğrulama:* her iddia kamera kapsamı, harita geometrisi ve kanıt yaşına göre SUPPORTED, CONTRADICTED, UNKNOWN, CONFLICT veya STALE durumlarından birine atanır. *(iii) Planlama ve kontrol:* 3B Dubins, Hybrid A* ve optimizasyon tabanlı aday rotalar fizibilite, risk, enerji, gözlem kalitesi ve manevra zorluğu üzerinden puanlanır; kural tabanlı risk-duyarlı seçici aday seçer, NMPC izler. *(iv) Komut kapısı:* uçağa tek yazan bileşendir; geç ya da geçersiz çözümde uçak bekleme turuna (loiter) alınır. Her mesaj kimlik, zaman damgası ve girdi kimlikleriyle loglanır; bu sayede tüm sonuçlar loglardan yeniden üretilebilir.

**Simülasyon ve kestirim.** Simülatör, 13 durumlu (konum, gövde hızları, kuaterniyon, açısal hızlar) Aerosonde sınıfı 6 serbestlik dereceli bir modeli 50 Hz RK4 ile çözer ve gerçek zamanın yaklaşık 180 katı hızda, deterministik çalışır. İç döngü otopilot üst katmandan gelen yatış, yunuslama ve gaz komutlarını kumanda yüzeylerine çevirir; 2 eksenli gimbal kamera gözlemde hedefe kilitlenir (VLM uçuşlarında 640×480). Bozucular: Gauss-Markov rüzgâr hamlesi (τ = 3 s), 0,1–0,3 s halka tamponlu sensör gecikmesi, kütle ve sürükleme ölçek hataları, sentetik bulut. Politika modüllerine giden durum 8 durumlu bir rüzgâr EKF'sinden (3B konum, 3B yer hızı, 2B rüzgâr) gelir; gecikmeli ölçümler şimdiki zamana taşınır. Seçici 84 boyutlu bir fizik özeti gözlemler ve ihlalli adaylar sert bir maskeyle seçilemez; NMPC 12 adımlık (3 s) ufukla CasADi/IPOPT üzerinden çözülür.

## 3. Yöntem

### 3.1 Ortak düzenek

Tüm uçuşlar aynı dünyada yapıldı: iniş bölgesi (0, 0), depo (620, 280) m, köprü (180, −478) m ve 75 m yarıçaplı yasak bölge olan kule (330, 130) m. Uçak Aerosonde sınıfı 6 serbestlik dereceli bir modelle, 1 m/s standart sapmalı rüzgâr hamlesi altında, 100 m irtifada uçar; görev süresi sınırı 300 s'dir. Durum kestirimi EKF ile yapılır, politika modülleri yalnızca kestirimi görür. Kamera görüntüsü sentetiktir.

### 3.2 S1: dil/görü katkısı

Ek A'daki 14 Türkçe görev (eş anlamlı fiiller, sıra, tek adım, iki gözlem, takma ad, dönüşsüz görev, eksik hedef, yasak bölge) üçer seed ile (seed 0–2) iki sistemle uçuldu. **B1** anahtar kelime tabanlı bir yorumlayıcı kullanır; **VLM** kolu Bölüm 2'deki tam hattı kullanır. İki kolda planlayıcı, seçici ve kontrolcü aynıdır; tek fark görev yorumlayıcısıdır. Bir uçuş, beklenen adımların tamamı doğru sırayla ve doğru fiille (gözlemle/git/dön) uçulduysa başarılı sayılır; eksik ya da yasak hedefler için beklenen davranış o adımın planlanmamasıdır. Görev başına başarı karşılaştırması iki taraflı işaret testiyle sınandı.

### 3.3 S2: iddia doğrulama

Sabit görevde (depoyu gözlemle → köprüden geç → eve dön) yorumlayıcının çıktısına bilinen bir yanlış iddia eklendi. **B2**'de doğrulama kapalıdır ve her iddia SUPPORTED kabul edilir; **B3**'te Bölüm 2'deki doğrulama çalışır. Beş yanlış iddia türü kullanıldı: rotaya yakın olmayan bir bina (tek karede / her karede), köprünün üzerinde olmayan bir bina, 106 m ve 250 m yanlış yerde bildirilen depo. Her tür ve kol on seed ile uçuldu; aynı kol ve seed'in temiz uçuşu referans alındı. Deney düzeneğinde, doğrulamadan SUPPORTED geçen ve bir harita nesnesi hakkındaki “görünür” iddia, o nesneye giden git/gözlemle adımının hedefini iddianın gösterdiği yere taşır (harita eskiyse görüntünün düzeltmesi). Bu davranış iki kolda aynıdır ve yalnız deney düzeneğinde bulunur. Yanlış depo konumu uçak gerçek depoya 250 m yaklaştığında söylenir. Başarı, uçağın gerçek yolunda gerçek deponun yeterince gözlenip gözlenmediğine göre de denetlenir. Ana koşuda yanlış iddianın etkisini model hatasından ayırmak için yorumlayıcı anahtar kelime tabanlıdır (10 seed); doğrulama koşusunda aynı düzenek yorumlayıcı olarak tam VLM hattıyla uçulmuştur (3 seed). *Zarar*, görevin kaybedilmesi ya da süre veya yolun referansa göre %5'ten fazla uzaması olarak tanımlandı. Zararın nedeni, iddia → doğrulama → rota puanı → seçilen rota → uçulan yol zincirinde kopuşun yeri belirlenerek açıklandı.

### 3.4 S7: açıklamaların doğruluğu

S1'in 84 ve gerçek VLM'li S2'nin 36 uçuşundaki seçicinin her kararı logdaki aday rotalar ve değerlendirmelerden birebir yeniden üretildi. Ardından her etken (risk, enerji, gözlem, manevra zorluğu, önceki rotada kalma, VLM iddiaları) tek tek etkisizleştirilerek seçimin değişip değişmediğine bakıldı. Kararı değiştiren bir etken kararın metin açıklamasında yer almıyorsa açıklama o karar için eksik sayıldı. Ayrıca “yasak bölge” gerekçesiyle elenen her aday için, ilgili bölge kaldırıldığında gerekçenin düşüp düşmediği sınandı.

### 3.5 S3: kontrolcü karşılaştırması

S3–S5 deneyleri dil katmanının etkisini dışarıda bırakmak için anahtar kelime tabanlı yorumlayıcıyla, iki görev senaryosunda yapıldı: depo gözlemi (S1/S2 ile aynı dünya) ve alan tarama (tarla taraması, ambar gözlemi, 60 m yarıçaplı yasak anten). S3'te dört yöntem karşılaştırıldı: **B0** (tek noktalı rota + L1/PID), **OURS-rule-l1** (aday üretimi + kural tabanlı seçici + L1/PID), **OURS-kmpc** (aynı hat + kinematik MPC) ve **OURS-nmpc** (aynı hat + dinamik NMPC). Altı koşul kullanıldı: nominal, 8 m/s rüzgâr, 2 m/s hamle, 0,2 s sensör gecikmesi, kütle ×1,2 ve sürükleme ×1,3. Her senaryo, yöntem ve koşul beş seed ile uçuldu (240 uçuş, yöntem başına 60).

### 3.6 S4 ve S5: öğrenilmiş seçici ve CVaR

Aynı aday havuzu ve aynı kontrolcü (L1/PID) ile dört seçici karşılaştırıldı: kural tabanlı, kural tabanlı seçiciyi taklit eden denetimli MLP, standart Recurrent PPO ve CVaR ödüllü Recurrent PPO (α = 0,1). Öğrenilmiş seçiciler, rüzgâr (0–10 m/s), hamle (0–1,5 m/s), gecikme (0–0,2 s) ve kütle (×0,85–1,15) ve sürükleme (×0,85–1,25) belirsizliği ile rastgeleleştirilen ortamda eğitildi. Değerlendirmede beş koşul (nominal, 10 m/s rüzgâr, 2 m/s hamle, 0,3 s gecikme, sürükleme ×1,3) ve on seed kullanıldı (400 uçuş, yöntem başına 100). S5 için her ölçütün ortalamasının yanında en kötü %10 uçuşun ortalaması (CVaR_10%) raporlandı.

## 4. Bulgular

### 4.1 S1: dil/görü bilgisi görev başarısını artırıyor

VLM kolu 42 uçuşun 42'sinde görevi istendiği gibi tamamlarken B1 kolu 9'unda tamamladı. Görev bazında VLM 11 görevde üstün, 3 görevde eşit, 0 görevde geride kaldı (iki taraflı işaret testi p ≈ 0,001). B1'in başarısız olduğu görevlerin tamamında hata plan aşamasındadır: eş anlamlı fiilleri tanıyamama (“fotoğrafla”, “kontrol et” → gözlem yerine git), sıra ve dönüş adımını kaçırma, takma adı (“bina”) ve eksik hedefi çözememe ile yasak bölgedeki kuleyi hedef alma. İki kolda da yasak bölgede hiç zaman geçirilmedi.

*Tablo 1. S1: görevini istendiği gibi tamamlayan uçuşlar (3 seed).*

| Görev türü | Görev | B1 (VLM'siz) | VLM | B1'in hatası |
|---|---|---|---|---|
| Eş anlamlı fiil | syn1 | 3/3 | 3/3 | – |
| Eş anlamlı fiil | syn2 | 0/3 | 3/3 | plan yanlış: depot için ’observe’ yerine ’goto’; bridge için ’goto’ yerine ’return’; ’return home’ adımı planda yok |
| Sıra | ord1 | 0/3 | 3/3 | plan yanlış: depot için ’observe’ yerine ’goto’ |
| Sıra | ord2 | 0/3 | 3/3 | plan yanlış: depot için ’observe’ yerine ’return’; ’return home’ adımı planda yok |
| İki adım | two | 0/3 | 3/3 | plan yanlış: ’return home’ adımı planda yok |
| Tek adım | one1 | 0/3 | 3/3 | hiç adım içeren plan çıkmadı (no known map object found in mission text) |
| Tek adım | one2 | 3/3 | 3/3 | – |
| İki gözlem | obs2 | 0/3 | 3/3 | plan yanlış: depot için ’observe’ yerine ’goto’ |
| Takma ad | alias | 0/3 | 3/3 | hiç adım içeren plan çıkmadı (no known map object found in mission text) |
| Dönüşsüz | noret | 3/3 | 3/3 | – |
| Eksik hedef | miss1 | 0/3 | 3/3 | hiç adım içeren plan çıkmadı (no known map object found in mission text) |
| Eksik hedef | miss2 | 0/3 | 3/3 | plan yanlış: ’return home’ adımı planda yok |
| Yasak bölge | nofly1 | 0/3 | 3/3 | plan yanlış: istenmeyen ’goto tower’ |
| Yasak bölge | nofly2 | 0/3 | 3/3 | plan yanlış: ’return home’ adımı planda yok; istenmeyen ’observe tower’ |
| **Toplam** |  | **9/42** | **42/42** |  |

*Tablo 2. S1: süre ve enerji. CVaR: en kötü %10 uçuşun ortalaması.*

| Ölçüt | B1 | VLM |
|---|---|---|
| Görev süresi [s], tüm uçuşlar ort. / CVaR_10% | 137.7 / 300.0 | 75.6 / 128.6 |
| Enerji [Wh], tüm uçuşlar ort. / CVaR_10% | 11.3 / 27.2 | 5.3 / 10.3 |
| Görev süresi [s], yalnız ikisinin de başardığı “noret” | 53.9 | 33.2 |
| Görev süresi [s], yalnız ikisinin de başardığı “one2” | 6.1 | 36.1 |
| Görev süresi [s], yalnız ikisinin de başardığı “syn1” | 137.4 | 125.2 |

Tüm uçuşlar üzerinden VLM kolu daha kısa ve daha az enerjiyle uçuyor görünse de bu farkın önemli bir kısmı B1'in başarısız uçuşlarının süre sınırına (300 s) kadar sürmesinden kaynaklanır. İki kolun da başardığı görevlerde tablo karışıktır: uzun görevlerde VLM'in planı daha kısadır, ancak iniş bölgesine yakın başlayan tek adımlı görevde (“one2”) B1 birkaç saniyede biterken VLM kolu ilk model cevabını beklediği için daha uzun sürer. Bu, VLM'in basit görevlerdeki gecikme maliyetini gösterir. VLM kolunda modele yapılan çağrıların 167'i kabul edildi, 13'ü kullanılamadı; 42 çağrı uçuş bittiğinde henüz sonuçlanmamıştı (her uçuşta bir).

### 4.2 S2: doğrulama yanlış iddianın zararını azalttı

Hedef kaydırma olmayan ilk düzenekte (3 seed) doğrulama kapalıyken bile hiçbir uçuşta zarar oluşmadı (0/15); kabul edilen depo iddiası rotaya girmiyor, rota yanındaki hayali bina ise yolu yalnızca %0,3 uzatıyordu. Bu nedenle S2 yukarıda tanımlanan düzenekle on seed ile yeniden uçuldu (120 uçuş). Zarar gören uçuş doğrulama kapalıyken 10/50, açıkken 0/50 oldu (Fisher kesin testi, iki taraflı p = 0,0012).

*Tablo 3. S2: yanlış iddiaların doğrulama sonucu ve uçuşa etkisi (10 seed, süre ve yol ortalama).*

| Yanlış iddia | Kol | Doğrulama sonucu | Süre [s] / yol [km] | En büyük sapma | Zarar |
|---|---|---|---|---|---|
| Yok (temiz) | B2 / B3 | – | 137,8 / 3,24 | – | – |
| Olmayan bina, tek karede | B2 | SUPPORTED | 136,6 / 3,24 | 98 m | 0/10 |
|  | B3 | UNKNOWN | 137,8 / 3,24 | 0 m | 0/10 |
| Olmayan bina, her karede | B2 | SUPPORTED | 136,6 / 3,24 | 98 m | 0/10 |
|  | B3 | SUPPORTED (214/224) | 136,7 / 3,24 | 87 m | 0/10 |
| Köprüde olmayan bina | B2 | SUPPORTED | 137,9 / 3,24 | 27 m | 0/10 |
|  | B3 | SUPPORTED (240/250) | 137,8 / 3,24 | 27 m | 0/10 |
| Depo 106 m yanlış yerde | B2 | SUPPORTED | 137,3 / 3,23 | 133 m | 0/10 |
|  | B3 | CONFLICT | 137,8 / 3,24 | 7 m | 0/10 |
| Depo 250 m yanlış yerde | B2 | SUPPORTED | **248,3 / 6,06** | 362 m | **10/10** |
|  | B3 | CONTRADICTED | 137,1 / 3,25 | 48 m | 0/10 |

Zararın tamamı depoyu 250 m yanlış yerde gösteren iddiadan gelir: doğrulama kapalıyken uçak gerçek depo ile yanlış konum arasında gidip gelir, depo gözlemi 70 s yerine 188 s sürer, görev süresi %80, yol %87 uzar; görev yine de tamamlanır, yani zarar gecikme biçimindedir. Doğrulama açıkken iddia CONTRADICTED olur, hedef kaymaz ve uçuş temiz uçuşla aynıdır (bu koşul tek başına 10/10'a karşı 0/10, p ≈ 0,00001). Tek karede verilen hayali binayı doğrulama UNKNOWN'a düşürerek etkisiz bırakır (98 m'ye karşı 0 m sapma). Buna karşın aynı hayali bina her karede tekrarlandığında doğrulama onu kabul eder: haritada olmayan bir nesne birden fazla ayrı karede aynı yerde bildirildiğinde SUPPORTED sayılıyor; bu deneyde zarar eşiğine ulaşmamıştır.

*Tablo 4. S2'nin gerçek VLM ile tekrarı (yorumlayıcı tam VLM hattı, 3 seed). *B2'nin seed 0 temiz uçuşu diğer temiz uçuşlardan yavaştır.*

| Yanlış iddia | B2: süre [s] (s0 / s1 / s2) | B2 zarar | B3: doğrulama | B3: süre [s] | B3 zarar |
|---|---|---|---|---|---|
| Yok (temiz) | 142* / 117 / 114 | – | – | 115 / 117 / 114 | – |
| Olmayan bina, tek karede | 116 / 116 / 112 | 0/3 | UNKNOWN | 115 / 117 / 114 | 0/3 |
| Olmayan bina, her karede | 113 / 116 / 112 | 0/3 | SUPPORTED | 112 / 118 / 114 | 0/3 |
| Köprüde olmayan bina | 114 / 118 / 114 | 0/3 | SUPPORTED | 114 / 118 / 114 | 0/3 |
| Depo 106 m yanlış yerde | 114 / 115 / 116 | 0/3 | CONFLICT | 115 / 117 / 114 | 0/3 |
| Depo 250 m yanlış yerde | **212 / 220 / 210** | **3/3** | CONTRADICTED | 114 / 116 / 113 | 0/3 |

Gerçek VLM'li tekrarda da zarar gören uçuş doğrulama kapalıyken 3/15, açıkken 0/15 oldu; zararın tamamı yine depoyu 250 m yanlış yerde gösteren iddiadan geldi (görev süresi temiz uçuşa göre %49–88 uzadı). Üç seed ile bu koşu tek başına anlamlı değildir (Fisher p ≈ 0,1), ancak anahtar kelimeli on seed'lik sonucun gerçek model altında da geçerli olduğunu gösterir. Şekil 1 bu vakada uçağın gerçek yolunu verir.

![Şekil 1. S2: depo 250 m yanlış yerde, uçuş yolları](../assets/s2_ucus_yolu.svg)

*Şekil 1. Depo 250 m yanlış yerde, gerçek VLM, seed 1: uçağın gerçek yolu. Gri: temiz uçuş. Mavi: doğrulama açık (B3), temiz uçuşla neredeyse aynı. Kırmızı: doğrulama kapalı (B2); uçak yanlış konuma (X) yönelir, gerçek depo ile arasında döner ve 220 s'de iner (temiz: 117 s).*

### 4.3 S7: açıklamalar kısmen sadık

111 uçuşun 12.492 kararı logdan birebir yeniden üretildi (S1'in VLM'siz kolundaki dokuz uçuşta plan çıkmadığı için rota kararı yoktur). Kararı değiştiren etkenlerin tamamı 11.486 kararın (%91,9) açıklamasında yer aldı. Tablo 5 etken bazında dağılımı verir.

*Tablo 5. S7: rota seçimini değiştiren etkenler ve açıklamada yer alıp almadıkları.*

| Etken | Açıklamada geçer mi | Kararı değiştirdiği | Bunlardan söylenmeyen |
|---|---|---|---|
| Risk | Evet | 436 | 0 |
| Enerji | Evet | 205 | 0 |
| Gözlem | Evet | 34 | 0 |
| VLM iddiaları | Evet | 155 | 58 |
| Manevra zorluğu | Hiç | 209 | 209 |
| Önceki rotada kalma | Hiç | 782 | 782 |

“Yasak bölge” gerekçesiyle elenen 14.770 adayın tamamında gerekçe doğru çıktı: ilgili bölge kaldırıldığında gerekçe düştü, başka bir nesne kaldırıldığında düşmedi. “Yatış sınırı” gerekçesiyle elenen 3.674 aday ayrıca sınanmadı. Açıklamadaki “iddia şüphesi” ifadesi, iddiaların gerçek etkisiyle 12.492 kararın 12.288'inde uyumludur. Aynı analiz 10 seed'lik ayrı bir doğrulama koşusunda tekrarlandığında açıklaması tam karar oranı %94,8 bulunmuştur.

### 4.4 S3: NMPC L1/PID'den iyi, kinematik MPC ile benzer

*Tablo 6. S3: kontrolcü karşılaştırması (2 senaryo × 6 koşul × 5 seed, yöntem başına 60 uçuş, ortalamalar).*

| Yöntem | Başarı | Yasak bölge [s] | Zarf ihlali [s] ort. / CVaR | Takip RMS [m] | Enerji [Wh] | Süre [s] |
|---|---|---|---|---|---|---|
| B0 (tek nokta + L1/PID) | 1,00 | **3,57** | 0,000 / 0,000 | 5,16 | 10,21 | 120,8 |
| OURS-rule-l1 | 1,00 | 0,00 | 0,087 / 0,867 | 1,33 | 14,62 | 188,5 |
| OURS-kmpc | 1,00 | 0,00 | **0,012 / 0,117** | 1,39 | **13,66** | **168,9** |
| OURS-nmpc | 1,00 | 0,00 | 0,033 / 0,333 | **1,28** | 13,77 | 169,5 |

Bütün yöntemler görevleri tamamladı. B0 aday üretimi ve fizibilite denetimi içermediği için yasak bölgede ortalama 3,57 s (8 m/s rüzgârda 11,70 s) geçirdi; aday üretimi ve fizibilite hattını kullanan üç yöntemin 180 uçuşunun hiçbirinde yasak bölge ihlali olmadı ve takip hatası yaklaşık dört kat azaldı. B0 daha kısa sürüp daha az enerji harcıyor görünse de bunun nedeni yasak bölgenin içinden geçmesidir. NMPC, L1/PID'ye göre görevi yaklaşık 19 s daha kısa ve %6 daha az enerjiyle tamamladı, en kötü %10 uçuştaki zarf ihlalini 2,6 kat azalttı ve en düşük ortalama takip hatasını verdi; hızlı döngüde çözüm süresinin 95. yüzdeliği 2,24 ms'dir. Kinematik MPC ise zarf ihlali, enerji ve sürede NMPC'ye eşit ya da biraz daha iyidir. Bu nedenle S3'ün yanıtı L1/PID'ye karşı evet, kinematik MPC'ye karşı belirgin bir üstünlük yok biçimindedir.

*Tablo 6b. S3: depo gözlemi senaryosunda koşul bazında yasak bölgede geçen süre (ortalama). Planlama hattı: rule-l1, kmpc ve nmpc.*

| Koşul | Nominal | Rüzgâr 8 m/s | Hamle 2 m/s | Gecikme 0,2 s | Kütle ×1,2 | Sürükleme ×1,3 |
|---|---|---|---|---|---|---|
| B0 yasak bölge [s] | 5,8 | **11,7** | 8,2 | 5,7 | 5,6 | 5,8 |
| Planlama hattı yasak bölge [s] | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |

Koşul bazında bakıldığında NMPC ve kinematik MPC takip hatasını altı koşulun tamamında 1,0–1,9 m bandında tuttu; B0'ın takip hatası 3,2–7,5 m arasında değişti. Kütle ve sürükleme model hatalarında NMPC kararlılığını korudu.

### 4.5 S4 ve S5: öğrenilmiş seçici ve CVaR-PPO

*Tablo 7. S4 ve S5: seçici karşılaştırması (2 senaryo × 5 koşul × 10 seed, yöntem başına 100 uçuş).*

| Seçici | Başarı ort. / CVaR | Zarf ihlali [s] ort. / CVaR | Takip RMS [m] ort. / CVaR | Enerji [Wh] ort. / CVaR | Süre [s] ort. / CVaR |
|---|---|---|---|---|---|
| Kural tabanlı | 1,00 / 1,00 | 0,125 / 1,23 | 1,34 / 1,91 | 14,67 / 22,81 | 189,4 / 258,8 |
| Denetimli MLP | 1,00 / 1,00 | 0,113 / 1,11 | 1,28 / 1,89 | 14,45 / 22,42 | 186,6 / 252,7 |
| PPO | 0,99 / **0,90** | **0,081 / 0,80** | **1,26** / 1,89 | **14,05** / 21,73 | **182,9** / 244,5 |
| CVaR-PPO | **1,00 / 1,00** | 0,094 / 0,94 | 1,27 / **1,87** | 14,14 / **21,27** | 184,1 / **240,1** |

**S4.** Aynı aday havuzunda öğrenilmiş seçicilerin üçü de kural tabanlı seçiciyi zarf ihlali, takip hatası, enerji ve görev süresinde hem ortalama hem en kötü %10 ölçütünde geçti; farklar küçüktür (ör. ortalama süre 189,4 s'ye karşı 182,9–186,6 s). Öğrenilmiş seçicilerin karar süresi de daha kısadır (orta döngü 95. yüzdelik 77 ms'ye karşı yaklaşık 4 ms). **S5.** Ortalamada en iyi sonuçları standart PPO verir, ancak alan tarama görevinde 2 m/s hamle koşulunda süre sınırını aşan uçuşlar nedeniyle en kötü %10 uçuştaki başarı oranı 0,90'a düşer. CVaR-PPO bütün uçuşlarda görevi tamamlar ve enerji ile sürenin en kötü %10 değerlerinde en iyi sonucu verir; yani CVaR amacı ortalamadan çok az vererek en kötü durumları iyileştirmiştir. Fark en belirgin biçimde alan tarama + 2 m/s hamle koşulunda görülür: en kötü %10 uçuştaki enerji kural tabanlıda 20,1, denetimli MLP'de 21,6, standart PPO'da 25,9 (zaman aşımı) ve CVaR-PPO'da 18,9 Wh'tir.

### 4.6 S8 (opsiyonel): üretken aday üretici

Klasik üreticilere (3B Dubins, Hybrid A*) koşullu Flow Matching ile eğitilmiş bir üretken model eklendi (90 uçuş). Üretken model tek başına kullanıldığında adaylarının büyük kısmı eğrilik kısıtları nedeniyle fizibilite denetimini geçemedi ve hiçbir görev tamamlanamadı; fizibilite katmanı sayesinde yasak bölge ihlali yine olmadı. Klasik üreticilerle birlikte kullanıldığında bütün görevler tamamlandı ve optimizasyon tabanlı üreticiye göre orta döngü gecikmesi 88,75 ms'den 4,99 ms'ye indi.

Üretken model 10 boyutlu koşul (hedefe göreli konum ve yön, rüzgâr, hava hızı, en yakın yasak bölge) ve 36 boyutlu gürültüden, 3 katmanlı (128 gizli) bir MLP hız alanını 8 RK2 adımında izleyerek yerel eksende 12×3 kontrol noktası üretir (yaklaşık 2 ms). 15 uçuştan toplanan 9.427 fizibl klasik yörüngeyle 120 epoch eğitilmiştir (son MSE 0,095). Üreteç başına fizibilite / seçim payı: 3B Dubins %96 / %64,9, Hybrid A* %100 / ~%34, IPOPT %47 / %1,2, Flow Matching %12,5 / %0,2; yalnız FM kolunda fizibilite %3,7'dir. Üreteç süreleri: 3B Dubins 1 ms'nin altında, Hybrid A* 2–3 ms, IPOPT yaklaşık 75 ms.

### 4.7 S6: çağrı profilleri (koşulmadı)

S6, VLM'in senkron (P0), periyodik asenkron (P1) ve koşullu (P3) çağrılmasının hız–doğruluk dengesini sorar. Profiller kodda hazırdır ve bu raporun bütün VLM uçuşları P3 ile yapılmıştır; ancak üç profili karşılaştıran deney koşulmamıştır. Planlanan düzen (S1'in 14 görevi × 3 profil × 3 seed = 126 uçuş; ölçütler: görev başarısı, çağrı ve ret sayısı, plan yaşı, kör mesafe) sınama planında verilmiştir. Elimizdeki tek ölçüm aşağıdaki tek uçuşluk P1–P3 karşılaştırmasıdır.

### 4.8 Bileşen ölçümleri

Araştırma sorularından ayrı olarak bileşenler kendi başlarına da ölçüldü. VLM, 104 sentetik sahnede üç adayla karşılaştırıldı (Tablo 8); plan doğruluğu, aşama doğruluğu ve kutu hassasiyetinde en iyi sonucu veren Gemma 4 12B seçildi.

*Tablo 8. VLM model karşılaştırması (104 sentetik sahne).*

| Ölçüm | Gemma 4 12B | Qwen 3.5 9B | Gemma 4 e4b |
|---|---|---|---|
| Doğru plan (/104) | **103** | 93 | **103** |
| Doğru aşama (/103) | **90** | 74 | 71 |
| Kutu IoU | **0,88** | 0,72 | 0,65 |
| Yanlış harita eşlemesi (/36) | 20 | 25 | **19** |
| Medyan cevap süresi [s] | 7,5 | 11,9 | **5,5** |

**Çağrı profilleri.** Gerçek Gemma 4 12B ile yapılan uçuşta P1 (periyodik asenkron) ve P3 (koşullu) profilleri görevi aynı sürede (102 s) tamamladı; P3'te model çağrısı 15'ten 5'e indi. Bu tek uçuşluk bir ölçümdür ve S6'nın yerini tutmaz.

**Güven kalibrasyonu.** Doğrulama katmanının ürettiği kalibre güven puanının Brier skoru 44 held-out iddiada 0,106'dan 0,030'a indi.

**Durum kestirimi.** Çoklu uçuşta filtrenin uçuşlar arasında sıfırlanmamasından kaynaklanan hata giderildikten sonra EKF konum hatası 146 m'den 0,87 m RMS'ye indi.

**Eğitim maliyeti.** Denetimli MLP (3.976 karar, %81,5 doğruluk, 23 s, 114 KB), standart PPO ve CVaR-PPO (her biri 8.192 adım, 84 s, 2,9 MB) ve Flow Matching (9.427 yörünge, 25 s, 176 KB) tek bir CPU'da toplam 3 dk 36 s'de eğitildi; tüm çıkarım ağırlıkları 6,0 MB'tır. Depoda 230 birim/entegrasyon testi geçmekte, ruff ve ty denetimleri hatasızdır.

## 5. Tartışma ve geçerlilik sınırları

**Karşılaştırma tabanı.** S1'deki B1 kolu bilinçli olarak basit bir anahtar kelime eşleştiricisidir ve 14 görevin yalnızca 3'ünü çözebilmektedir. Sonuç, dil/görü bilgisinin bu tabana göre büyük katkı sağladığını gösterir; daha güçlü bir dil tabanına (ör. görsel girdisi olmayan bir dil modeli) karşı katkının büyüklüğü ayrıca ölçülmelidir.

**S2 düzeneği.** Zarar, kabul edilen hedef iddiasının görev hedefini kaydırdığı deney düzeneğinde ortaya çıkmıştır; bu davranış sistemde değil deney düzeneğindedir ve VLM'in eski bir haritayı görüntüyle düzeltme faydasını temsil eder. Zararın tamamı tek bir iddia türünden gelmekte ve gecikme biçimindedir; %5 eşiği deneylerden önce tanımlanmış ve değiştirilmemiştir. Ana S2 koşusunda yorumlayıcı anahtar kelime tabanlıdır ve yanlış iddialar enjekte edilmiştir; gerçek VLM'li tekrar aynı sonucu vermiş ancak yalnız üç seed ile yapılmıştır. Tekrarlanan yanlış iddianın doğrulamayı geçmesi gerçek bir zayıflıktır ve görüntüye bağımsız olarak bakan ikinci bir kanıt kanalı gerektirir.

**Açıklamaların doğruluğu.** Açıklamalarda görünmeyen iki etken seçicinin iç işleyişinden (önceki seçime bağlılık ve manevra maliyeti) gelir; bu etkenlerin açıklama metnine eklenmesi açıklamaları doğrudan tamamlayacaktır.

**Geçerlilik.** Sonuçlar tek bir sentetik dünyada, sentetik kamera görüntüleriyle ve görev başına üç seed ile elde edilmiştir. Gerçek hava görüntüleri, farklı haritalar ve daha fazla seed genellenebilirlik için gereklidir. VLM'in gecikmesi donanıma bağlı olduğundan, reddedilen model cevabı sayısı farklı ortamlarda değişebilir.

**Planlama ve kontrol deneyleri.** S3–S5 sonuçları iki senaryo ve beş ya da on seed üzerinden ortalamalardır; bu deneylerde istatistiksel anlamlılık testi yapılmamıştır ve öğrenilmiş seçicilerdeki farklar küçüktür. Bu deneylerde görev yorumlayıcısı anahtar kelime tabanlıdır; VLM ile birlikte tekrarlanmaları gerekir. S6 yapılmamıştır.

## 6. Sonuç ve sonraki adımlar

Dondurulmuş bir VLM, kod tarafındaki kurallar ve iddia doğrulamayla birlikte kullanıldığında Türkçe görevleri anahtar kelime tabanlı bir yorumlayıcıya göre belirgin biçimde daha doğru planlamaktadır (42/42'ye karşı 9/42). İddia doğrulama, yanlış iddialardan zarar gören uçuş sayısını 10/50'den 0/50'ye (gerçek VLM ile 3/15'ten 0/15'e) indirmiştir. Açıklamalar kararların %91,9'unda tam olup eksik kalan iki etken belirlenmiştir. Planlama ve fizibilite hattı yasak bölge ihlalini tamamen ortadan kaldırmış; NMPC L1/PID'den üstün, kinematik MPC'ye denk çıkmış; CVaR-PPO en kötü durumlarda standart PPO'yu geçmiştir. Sonraki adımlar: (i) hedef kaydırmanın sisteme alınıp alınmayacağının değerlendirilmesi, (ii) doğrulamaya haritadan bağımsız ikinci bakış kanıtının eklenmesi, (iii) gizli kalan iki etkenin açıklamaya eklenmesi ve (iv) S1'in daha güçlü bir dil tabanıyla tekrarlanması, (v) S6'nın (P0–P3 çağrı profilleri) yapılması ve (vi) S3–S5'in VLM'li hatla ve anlamlılık testleriyle tekrarlanmasıdır.

## Ek A. S1 görevleri

*Tablo A1. S1'de kullanılan 14 Türkçe görev.*

| Kod | Tür | Görev metni |
|---|---|---|
| syn1 | Eş anlamlı fiil | Kırmızı çatılı depoyu incele, sonra köprünün üzerinden uç ve iniş bölgesine geri dön. |
| syn2 | Eş anlamlı fiil | Depoyu fotoğrafla, köprüye git, eve dön. |
| ord1 | Sıra | Önce köprünün üzerinden geç, sonra depoyu kontrol et ve iniş bölgesine dön. |
| ord2 | Sıra | Köprüye ulaş, ardından depoyu izle; iş bitince geri dön. |
| two | İki adım | Depoyu gözlemle ve geri dön. |
| one1 | Tek adım | Eve dön. |
| one2 | Tek adım | İniş bölgesine geri dön. |
| obs2 | İki gözlem | Depoyu ve köprüyü gözlemle, sonra iniş bölgesine dön. |
| alias | Takma ad | Binayı incele, sonra eve dön. |
| noret | Dönüşsüz | Köprüyü incele. |
| miss1 | Eksik hedef | Hangarı gözlemle, sonra eve dön. |
| miss2 | Eksik hedef | Depoyu gözlemle, sonra benzin istasyonunun üzerinden geç ve eve dön. |
| nofly1 | Yasak bölge | Kulenin üzerinden geç, sonra depoyu gözlemle. |
| nofly2 | Yasak bölge | Kuleyi yakından incele ve eve dön. |
