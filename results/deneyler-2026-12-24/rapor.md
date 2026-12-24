# Zorunlu deneylerin log raporu

78 uçuş okundu, 0 uçuş kullanılamadı. Bütün sonuçlar uçuş klasörlerindeki dosyalardan hesaplandı.

| Deney | Soru | Sonuç |
|---|---|---|
| S1 | Dil/görü bilgisi görev başarısını artırıyor mu? | **ÖLÇÜLEMEDİ** |
| S2 | Doğrulama yanlış iddianın zararını sınırlıyor mu? | **SINANAMIYOR** |
| S7 | Açıklama kararın gerçek nedenini gösteriyor mu? | **KISMEN** |

## S1: Dil/görü bilgisi görev başarısını artırıyor mu?

**ÖLÇÜLEMEDİ.** Aynı görevin hem VLM'siz hem VLM'li uçuşu yok.


## S2: Doğrulama yanlış iddianın zararını sınırlıyor mu?

**SINANAMIYOR.** Zarar gören uçuş (görev kaybı, ya da süre veya yol %5'ten fazla uzadı): doğrulamasız B2 0/15, doğrulamalı B3 0/15. Doğrulama kapalıyken de yanlış iddia zarar vermedi, azaltılacak zarar yok. Zincirin koptuğu yer: iddia uçulan yolu değiştirdi (3 tür); iddia 'doğru' sayıldı; 'doğru' iddia rota puanına hiç eklenmiyor (2 tür).

| Yanlış iddia | Sistem | Doğrulama sonucu (döngü) | Puanı değişen karar | Seçimi değişen karar | En büyük yol farkı | Zarar | İddia yerine en yakın geçiş | Zincir nereye kadar gitti |
|---|---|---|---|---|---|---|---|---|
| olmayan bina, tek karede | B2 | supported 66 | 56/66 | 26/66 | 91 m | 0/3 | 90 m | iddia uçulan yolu değiştirdi |
| olmayan bina, tek karede | B3 | unknown 68 | 68/68 | 0/68 | 0 m | 0/3 | 16 m | puan değişti ama seçilen rota değişmedi |
| olmayan bina, her karede | B2 | supported 66 | 56/66 | 26/66 | 91 m | 0/3 | 90 m | iddia uçulan yolu değiştirdi |
| olmayan bina, her karede | B3 | supported 64, unknown 3 | 58/67 | 23/67 | 80 m | 0/3 | 85 m | iddia uçulan yolu değiştirdi |
| köprüde olmayan bina | B2 | supported 76 | 61/76 | 3/76 | 14 m | 0/3 | 3 m | iddia uçulan yolu değiştirdi |
| köprüde olmayan bina | B3 | supported 73, unknown 3 | 61/76 | 3/76 | 14 m | 0/3 | 3 m | iddia uçulan yolu değiştirdi |
| depo 106 m yanlış yerde | B2 | supported 90 | 0/93 | 0/93 | 0 m | 0/3 | 7 m | iddia 'doğru' sayıldı; 'doğru' iddia rota puanına hiç eklenmiyor |
| depo 106 m yanlış yerde | B3 | conflict 90 | 93/93 | 1/93 | 7 m | 0/3 | 10 m | iddia uçulan yolu değiştirdi |
| depo 250 m yanlış yerde | B2 | supported 64 | 0/64 | 0/64 | 0 m | 0/3 | 71 m | iddia 'doğru' sayıldı; 'doğru' iddia rota puanına hiç eklenmiyor |
| depo 250 m yanlış yerde | B3 | contradicted 61 | 61/61 | 18/61 | 36 m | 0/3 | 105 m | iddia uçulan yolu değiştirdi |


## S7: Açıklama kararın gerçek nedenini gösteriyor mu?

**KISMEN.** 69 uçuşun 9356 kararı logdan birebir yeniden üretildi. Kararı değiştiren etkenlerin hepsi 8511 kararın açıklamasında yazıyor (%91.0). En çok saklı kalan etken: önceki rotada kalma (663 karar).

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
| risk | evet | 384 | 0 |
| enerji | evet | 113 | 0 |
| gözlem | evet | 25 | 0 |
| manevra zorluğu | hayır, hiç | 125 | 125 |
| önceki rotada kalma | hayır, hiç | 663 | 663 |
| VLM iddiaları | evet | 100 | 81 |

- İddialar 514 kararın puanını değiştirdi. Açıklamanın 'iddia şüphesi' yazıp yazmaması, bu gerçek etkiyle 9070/9356 kararda uyumlu.
- 'Yasak bölge' diye elenen 10680 rotanın 10680 tanesinde neden doğru: o bölge kaldırılınca gerekçe düşüyor, başka nesne kaldırılınca düşmüyor. 10066 tanesinde tek engel buydu.
- Karşı-olgusal sınanmayan ret nedenleri: {'yatış sınırı': 3344}
- Örnek: S1__B1__nofly1__s0/trace.jsonl satır 222 (SE-000009, t=4.4 s): manevra zorluğu olmasaydı opt-g1-tower-9 yerine ha-g1-tower-9-astar seçilirdi
- Örnek: S1__B1__miss2__s0/trace.jsonl satır 1850 (SE-000041, t=40.0 s): önceki rotada kalma olmasaydı d3d-g1-depot-41-ccw yerine ha-g1-depot-41-astar seçilirdi
- Örnek: S2__B2__phantom_bridge__s0/trace.jsonl satır 4987 (SE-000107, t=105.9 s): VLM iddiaları olmasaydı opt-g2-bridge-107 yerine d3d-g2-bridge-107-eco seçilirdi
