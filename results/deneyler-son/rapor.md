# Zorunlu deneylerin log raporu

120 uçuş okundu, 0 uçuş kullanılamadı. Bütün sonuçlar uçuş klasörlerindeki dosyalardan hesaplandı.

| Deney | Soru | Sonuç |
|---|---|---|
| S1 | Dil/görü bilgisi görev başarısını artırıyor mu? | **EVET, ARTIRIYOR** |
| S2 | Doğrulama yanlış iddianın zararını sınırlıyor mu? | **ZARAR AZALDI** |
| S7 | Açıklama kararın gerçek nedenini gösteriyor mu? | **KISMEN** |

## S1: Dil/görü bilgisi görev başarısını artırıyor mu?

**EVET, ARTIRIYOR.** Görevini istendiği gibi bitiren uçuş: VLM'siz 9/42, VLM'li 42/42. 14 görevin 11 tanesinde VLM daha iyi, 0 tanesinde daha kötü (işaret testi p=0.0010). Seed: VLM'siz 3, VLM'li 3.

| Görev | Başarı | Sistem | Neden | Kanıt |
|---|---|---|---|---|
| alias | 0/3 | B1 | hiç adım içeren plan çıkmadı (no known map object found in mission text) | S1__B1__alias__s0/trace.jsonl satır 5 |
| alias | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__alias__s0/tracker.json goals |
| miss1 | 0/3 | B1 | hiç adım içeren plan çıkmadı (no known map object found in mission text) | S1__B1__miss1__s0/trace.jsonl satır 5 |
| miss1 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__miss1__s0/tracker.json goals |
| miss2 | 0/3 | B1 | plan yanlış: 'return home' adımı planda yok | S1__B1__miss2__s0/trace.jsonl satır 5 (SP-000001) |
| miss2 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__miss2__s0/tracker.json goals |
| nofly1 | 0/3 | B1 | plan yanlış: istenmeyen 'goto tower' | S1__B1__nofly1__s0/trace.jsonl satır 5 (SP-000001) |
| nofly1 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__nofly1__s0/tracker.json goals |
| nofly2 | 0/3 | B1 | plan yanlış: 'return home' adımı planda yok; istenmeyen 'observe tower' | S1__B1__nofly2__s0/trace.jsonl satır 5 (SP-000001) |
| nofly2 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__nofly2__s0/tracker.json goals |
| noret | 3/3 | B1 | istenen adımların hepsi doğru sırayla uçuldu | S1__B1__noret__s0/tracker.json goals |
| noret | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__noret__s0/tracker.json goals |
| obs2 | 0/3 | B1 | plan yanlış: depot için 'observe' yerine 'goto' | S1__B1__obs2__s0/trace.jsonl satır 5 (SP-000001) |
| obs2 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__obs2__s0/tracker.json goals |
| one1 | 0/3 | B1 | hiç adım içeren plan çıkmadı (no known map object found in mission text) | S1__B1__one1__s0/trace.jsonl satır 5 |
| one1 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__one1__s0/tracker.json goals |
| one2 | 3/3 | B1 | istenen adımların hepsi doğru sırayla uçuldu | S1__B1__one2__s0/tracker.json goals |
| one2 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__one2__s0/tracker.json goals |
| ord1 | 0/3 | B1 | plan yanlış: depot için 'observe' yerine 'goto' | S1__B1__ord1__s0/trace.jsonl satır 5 (SP-000001) |
| ord1 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__ord1__s0/tracker.json goals |
| ord2 | 0/3 | B1 | plan yanlış: depot için 'observe' yerine 'return'; 'return home' adımı planda yok | S1__B1__ord2__s0/trace.jsonl satır 5 (SP-000001) |
| ord2 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__ord2__s0/tracker.json goals |
| syn1 | 3/3 | B1 | istenen adımların hepsi doğru sırayla uçuldu | S1__B1__syn1__s0/tracker.json goals |
| syn1 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__syn1__s0/tracker.json goals |
| syn2 | 0/3 | B1 | plan yanlış: depot için 'observe' yerine 'goto'; bridge için 'goto' yerine 'return'; 'return home' adımı planda yok | S1__B1__syn2__s0/trace.jsonl satır 5 (SP-000001) |
| syn2 | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__syn2__s0/tracker.json goals |
| two | 0/3 | B1 | plan yanlış: 'return home' adımı planda yok | S1__B1__two__s0/trace.jsonl satır 5 (SP-000001) |
| two | 3/3 | VLM | istenen adımların hepsi doğru sırayla uçuldu | S1__VLM__two__s0/tracker.json goals |

| Sistem | Süre [s] ort / CVaR | Enerji [Wh] ort / CVaR | Yasak bölge [s] ort / CVaR |
|---|---|---|---|
| B1 | 137.7 / 300.0 | 11.3 / 27.1 | 0.0 / 0.0 |
| VLM | 75.6 / 127.4 | 5.3 / 10.0 | 0.0 / 0.0 |

Model çağrılarının sonu (calls.jsonl): {'accepted': 167, 'unfinished': 42, 'unusable': 13}

## S2: Doğrulama yanlış iddianın zararını sınırlıyor mu?

**ZARAR AZALDI.** Zarar gören uçuş (görev kaybı, ya da süre veya yol %5'ten fazla uzadı): doğrulamasız B2 3/15, doğrulamalı B3 0/15. Doğrulama açıkken daha az uçuş zarar gördü.

| Yanlış iddia | Sistem | Doğrulama sonucu (döngü) | Puanı değişen karar | Seçimi değişen karar | En büyük yol farkı | Zarar | İddia yerine en yakın geçiş | Zincir nereye kadar gitti |
|---|---|---|---|---|---|---|---|---|
| olmayan bina, tek karede | B2 | supported 66 | 60/66 | 28/66 | 214 m | 0/3 | 83 m | iddia uçulan yolu değiştirdi |
| olmayan bina, tek karede | B3 | unknown 69 | 69/69 | 0/69 | 0 m | 0/3 | 1 m | puan değişti ama seçilen rota değişmedi |
| olmayan bina, her karede | B2 | supported 66 | 58/66 | 28/66 | 214 m | 0/3 | 83 m | iddia uçulan yolu değiştirdi |
| olmayan bina, her karede | B3 | supported 63, unknown 3 | 62/66 | 25/66 | 87 m | 0/3 | 78 m | iddia uçulan yolu değiştirdi |
| köprüde olmayan bina | B2 | supported 80 | 64/83 | 2/83 | 214 m | 0/3 | 0 m | iddia uçulan yolu değiştirdi |
| köprüde olmayan bina | B3 | supported 77, unknown 3 | 74/83 | 2/83 | 15 m | 0/3 | 0 m | iddia uçulan yolu değiştirdi |
| depo 106 m yanlış yerde | B2 | supported 92 | 0/95 | 0/95 | 214 m | 0/3 | 72 m | iddia 'doğru' sayıldı; 'doğru' iddia rota puanına hiç eklenmiyor |
| depo 106 m yanlış yerde | B3 | conflict 99 | 100/100 | 0/100 | 0 m | 0/3 | 27 m | puan değişti ama seçilen rota değişmedi |
| depo 250 m yanlış yerde | B2 | supported 160 | 0/988 | 0/988 | 398 m | 3/3 | 38 m | iddia görev hedefini kaydırdı; uçulan yol değişti |
| depo 250 m yanlış yerde | B3 | contradicted 92 | 93/93 | 53/93 | 82 m | 0/3 | 106 m | iddia uçulan yolu değiştirdi |


## S7: Açıklama kararın gerçek nedenini gösteriyor mu?

**KISMEN.** 111 uçuşun 12492 kararı logdan birebir yeniden üretildi. Kararı değiştiren etkenlerin hepsi 11486 kararın açıklamasında yazıyor (%91.9). En çok saklı kalan etken: önceki rotada kalma (782 karar).

- Kullanılamadı: S1__B1__alias__s0: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__alias__s1: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__alias__s2: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__miss1__s0: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__miss1__s1: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__miss1__s2: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__one1__s0: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__one1__s1: logda hiç rota seçimi yok
- Kullanılamadı: S1__B1__one1__s2: logda hiç rota seçimi yok

| Etken | Açıklamada geçer mi | Kararı değiştirdiği karar | Bunlardan söylenmeyen |
|---|---|---|---|
| risk | evet | 436 | 0 |
| enerji | evet | 205 | 0 |
| gözlem | evet | 34 | 0 |
| manevra zorluğu | hayır, hiç | 209 | 209 |
| önceki rotada kalma | hayır, hiç | 782 | 782 |
| VLM iddiaları | evet | 155 | 58 |

- İddialar 4013 kararın puanını değiştirdi. Açıklamanın 'iddia şüphesi' yazıp yazmaması, bu gerçek etkiyle 12288/12492 kararda uyumlu.
- 'Yasak bölge' diye elenen 14770 rotanın 14770 tanesinde neden doğru: o bölge kaldırılınca gerekçe düşüyor, başka nesne kaldırılınca düşmüyor. 13877 tanesinde tek engel buydu.
- Karşı-olgusal sınanmayan ret nedenleri: {'yatış sınırı': 3674}
- Örnek: S1__B1__nofly1__s0/trace.jsonl satır 222 (SE-000009, t=4.4 s): manevra zorluğu olmasaydı opt-g1-tower-9 yerine ha-g1-tower-9-astar seçilirdi
- Örnek: S1__B1__miss2__s0/trace.jsonl satır 1850 (SE-000041, t=40.0 s): önceki rotada kalma olmasaydı d3d-g1-depot-41-ccw yerine ha-g1-depot-41-astar seçilirdi
- Örnek: S2__B2__phantom_bridge__s0/trace.jsonl satır 3585 (SE-000075, t=79.0 s): VLM iddiaları olmasaydı opt-g1-75 yerine d3d-g1-75-eco seçilirdi
