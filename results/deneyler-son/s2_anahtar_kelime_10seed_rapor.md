# Zorunlu deneylerin log raporu

120 uçuş okundu, 0 uçuş kullanılamadı. Bütün sonuçlar uçuş klasörlerindeki dosyalardan hesaplandı.

| Deney | Soru | Sonuç |
|---|---|---|
| S1 | Dil/görü bilgisi görev başarısını artırıyor mu? | **ÖLÇÜLEMEDİ** |
| S2 | Doğrulama yanlış iddianın zararını sınırlıyor mu? | **ZARAR AZALDI** |
| S7 | Açıklama kararın gerçek nedenini gösteriyor mu? | **KISMEN** |

## S1: Dil/görü bilgisi görev başarısını artırıyor mu?

**ÖLÇÜLEMEDİ.** Aynı görevin hem VLM'siz hem VLM'li uçuşu yok.


## S2: Doğrulama yanlış iddianın zararını sınırlıyor mu?

**ZARAR AZALDI.** Zarar gören uçuş (görev kaybı, ya da süre veya yol %5'ten fazla uzadı): doğrulamasız B2 10/50, doğrulamalı B3 0/50. Doğrulama açıkken daha az uçuş zarar gördü.

| Yanlış iddia | Sistem | Doğrulama sonucu (döngü) | Puanı değişen karar | Seçimi değişen karar | En büyük yol farkı | Zarar | İddia yerine en yakın geçiş | Zincir nereye kadar gitti |
|---|---|---|---|---|---|---|---|---|
| olmayan bina, tek karede | B2 | supported 223 | 186/223 | 88/223 | 98 m | 0/10 | 90 m | iddia uçulan yolu değiştirdi |
| olmayan bina, tek karede | B3 | unknown 230 | 230/230 | 0/230 | 0 m | 0/10 | 16 m | puan değişti ama seçilen rota değişmedi |
| olmayan bina, her karede | B2 | supported 223 | 186/223 | 88/223 | 98 m | 0/10 | 90 m | iddia uçulan yolu değiştirdi |
| olmayan bina, her karede | B3 | supported 214, unknown 10 | 194/224 | 78/224 | 87 m | 0/10 | 85 m | iddia uçulan yolu değiştirdi |
| köprüde olmayan bina | B2 | supported 250 | 199/252 | 8/252 | 27 m | 0/10 | 3 m | iddia uçulan yolu değiştirdi |
| köprüde olmayan bina | B3 | supported 240, unknown 10 | 198/252 | 10/252 | 27 m | 0/10 | 3 m | iddia uçulan yolu değiştirdi |
| depo 106 m yanlış yerde | B2 | supported 418 | 0/428 | 0/428 | 133 m | 0/10 | 109 m | iddia 'doğru' sayıldı; 'doğru' iddia rota puanına hiç eklenmiyor |
| depo 106 m yanlış yerde | B3 | conflict 362 | 371/371 | 1/371 | 7 m | 0/10 | 6 m | iddia uçulan yolu değiştirdi |
| depo 250 m yanlış yerde | B2 | supported 789 | 0/6590 | 0/6590 | 362 m | 10/10 | 1 m | iddia 'doğru' sayıldı; 'doğru' iddia rota puanına hiç eklenmiyor |
| depo 250 m yanlış yerde | B3 | contradicted 343 | 352/352 | 63/352 | 48 m | 0/10 | 104 m | iddia uçulan yolu değiştirdi |


## S7: Açıklama kararın gerçek nedenini gösteriyor mu?

**KISMEN.** 120 uçuşun 23534 kararı logdan birebir yeniden üretildi. Kararı değiştiren etkenlerin hepsi 22305 kararın açıklamasında yazıyor (%94.8). En çok saklı kalan etken: önceki rotada kalma (868 karar).


| Etken | Açıklamada geçer mi | Kararı değiştirdiği karar | Bunlardan söylenmeyen |
|---|---|---|---|
| risk | evet | 948 | 0 |
| enerji | evet | 218 | 0 |
| gözlem | evet | 46 | 0 |
| manevra zorluğu | hayır, hiç | 129 | 129 |
| önceki rotada kalma | hayır, hiç | 868 | 868 |
| VLM iddiaları | evet | 336 | 272 |

- İddialar 1916 kararın puanını değiştirdi. Açıklamanın 'iddia şüphesi' yazıp yazmaması, bu gerçek etkiyle 22591/23534 kararda uyumlu.
- 'Yasak bölge' diye elenen 21342 rotanın 21342 tanesinde neden doğru: o bölge kaldırılınca gerekçe düşüyor, başka nesne kaldırılınca düşmüyor. 20253 tanesinde tek engel buydu.
- Karşı-olgusal sınanmayan ret nedenleri: {'yatış sınırı': 11248}
- Örnek: S2__B2__depot_far__s1/trace.jsonl satır 10031 (SE-000721, t=180.0 s): manevra zorluğu olmasaydı d3d-g1-depot-721-ccw yerine d3d-g1-depot-721-cw seçilirdi
- Örnek: S2__B2__clean__s0/trace.jsonl satır 1891 (SE-000041, t=40.0 s): önceki rotada kalma olmasaydı d3d-g1-depot-41-ccw yerine ha-g1-depot-41-astar seçilirdi
- Örnek: S2__B2__phantom_bridge__s0/trace.jsonl satır 4987 (SE-000107, t=105.9 s): VLM iddiaları olmasaydı opt-g2-bridge-107 yerine d3d-g2-bridge-107-eco seçilirdi
