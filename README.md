# PINN Jeffrey–Hamel: Blood-Based Ternary Nanofluid

**Parametrik Physics-Informed Neural Network (PINN)** ile Jeffrey–Hamel konverjan/diverjan kanallarda kan temelli üç bileşenli nanoakışkan akışının modellemesi.

**Makale:** Günay & Erdem (2025) — *Investigation of temperature jump, first and second-order velocity slip effects on blood-based ternary nanofluid flow in convergent/divergent channels*

---

## 1. Fiziksel Problem

Konverjan/diverjan kanallarda kan (blood) esaslı **ternary nanofluid** akışı: kan + Al₂O₃ + TiO₂ + Ag nanopartikülleri. İncelemeler:
- Birinci ve ikinci mertebe hız kayması (velocity slip)
- Sıcaklık sıçraması (temperature jump)
- Boyutsuz açı `η ∈ [0, 1]` boyunca hız `F(η)` ve sıcaklık `Θ(η)` profilleri

### Girdi Parametreleri

| Parametre | Açıklama | Tipik aralık |
|-----------|----------|--------------|
| η | Boyutsuz açı (0 = merkez, 1 = duvar) | [0, 1] |
| Re | Reynolds sayısı | 10–200 |
| Ha | Hartmann sayısı | 10–40 |
| α | Kanal yarı açısı (radyan) | ±5° |
| s1 | Birinci mertebe slip katsayısı | 0–0.6 |
| m | Sıcaklık jump parametresi | 0–0.6 |
| Pr | Prandtl sayısı | 20–22 |
| Ec | Eckert sayısı | 0.05–0.1 |
| n | Nanopartikül şekil faktörü | 3–8.6 |

### Çıktılar

- **F(η)** — boyutsuz radyal hız profili
- **Θ(η)** — boyutsuz sıcaklık profili
- **F'(η), Θ'(η)** — autograd ile türevler

---

## 2. A1–A5 Katsayıları (`compute_A`)

Makaledeki Table 2’ye göre kan ve nanopartikül özellikleri kullanılarak 5 katsayı hesaplanır:

- **A1**: Viskozite oranı (Einstein/ Brinkman benzeri)
- **A2**: Yoğunluk oranı (ρ_hnf / ρ_f)
- **A3**: Isı kapasitesi oranı (ρc_p)
- **A4**: Termal iletkenlik oranı (Maxwell modeli, şekil faktörü n ile)
- **A5**: Elektrik iletkenliği oranı

Nanoakışkan bileşimleri: PHI1=PHI2=PHI3=0.02 (her nanopartikül %2 hacim kesri).

---

## 3. Diferansiyel Denklemler

### Eq 9 — Momentum (integral formu)

Orijinal 3. mertebe denklem integre edilip şu hale getirilir:

```
F'' + K·F + M·F² = C
```

- **K** = 4α² − (A5/A1)·Ha²·α²
- **M** = (A2/A1)·Re·α
- **C** = η=0 sınır koşulundan: C = F''(0) + K + M  
  (F(0)=1 → F''(0)+K·1+M·1²=C)

C sabit değil, her forward pass’te η=0’da modelden F''(0) hesaplanarak bulunur.

### Eq 10 — Enerji

```
Θ'' + 4α²Θ + 2(A3/A4)α²·Pr·F·Θ + (A1/A4)·(Pr·Ec/Re)·(4α²F² + F'²) = 0
```

Isı taşınımı, viskoz dissipasyon ve duvar kaymalarını içerir.

### Eq 11 — Duvar sınır koşulları (η=1)

- **Momentum kayması:** F(1) + c·F'(1) = 0, c = (A1/A2)·s1
- **Sıcaklık jump:** Θ(1) = 1 − m·Θ'(1)

### η=0 sınır koşulları

- F(0) = 1, F'(0) = 0, Θ'(0) = 0 — bunlar **ansatz** ile otomatik sağlanır.

---

## 4. Model Mimarisi (`PINN` sınıfı)

### Girdi

- η (tek boyut)
- 8 parametre [0,1]’e normalize: Re, Ha, α, s1, m, Pr, Ec, n  
  Toplam **9 girdi** (η + 8 parametre).

### Yapı

1. **Backbone**: 9 → 128 → 128 → 128 → 64 (SiLU aktivasyon)
2. **f_out**: 64 → 64 → 64 → 32 → 1 (`f` çıkışı)
3. **theta_out**: 64 → 64 → 64 → 32 → 1 (`θ` çıkışı)

### Ansatz (hard BC uyumu)

```
F(η)  = 1 + η²·f(η, params)
Θ(η)  = 1 + η²·θ(η, params)
```

- η=0 → F=1, F'=0, Θ=1, Θ'=0 otomatik.
- Ağ sadece `f` ve `θ` öğrenir; sınır koşulları yapısal olarak sağlanır.

### Aktivasyon

- **SiLU (Swish)** — PINN’lerde genelde ReLU’dan daha stabil.

---

## 5. Loss Fonksiyonları

### L9 — Momentum (Eq 9)

1. η=0’da model çağrılır, F''(0) autograd ile hesaplanır.
2. C = F''(0) + K + M (`.detach()` ile gradyan sadece F üzerinden akar).
3. Tüm η kolokasyon noktalarında: residual = F'' + K·F + M·F² − C
4. Normalize edilip **Huber loss** uygulanır (aykırı değerlere karşı dayanıklı).

### L10 — Enerji (Eq 10)

- Tüm η noktalarında Eq 10 residual hesaplanır.
- Ölçekleme: max(1, katsayılar) ile bölünür.
- Huber loss uygulanır.

### L_bc — Duvar sınır koşulları (η=1)

- F(1) + c·F'(1) = 0 → (F + c·F')²
- Θ(1) = 1 − m·Θ'(1) → (Θ − (1 − m·Θ'))²  
  Toplam L_bc = bu iki terimin toplamı.

### L_data — Duvar verisi anchoring

- Table 6+7’deki **train** örnekleri için F(1), F'(1), Θ(1), Θ'(1) referans değerleri var.
- Modelin bu noktalardaki tahminleri referanslarla MSE ile karşılaştırılır.
- Gözetimli öğrenme ile fizik kayıplarını güçlendirir.

### Toplam loss (continuation eğitiminde)

```
L = L9 + L10 + w_bc·L_bc + w_data·L_data
```

- Varsayılan: `w_bc=100`, `w_data=5.0`

---

## 6. Veri: Table 6 + Table 7

### Table 6 (26 satır)

Makaledeki tablodan alınan tam duvar değerleri:

- **Re etkisi** (Ha=10, s1=0.1): Re=10,50,100,150,200, α=±5°
- **Ha etkisi** (Re=50, s1=0.1): Ha=10,20,30,40, α=±5°
- **s1 etkisi** (Re=50, Ha=10): s1=0,0.2,0.4,0.6, α=±5°

Her satırda: Re, Ha, α, s1, m, Pr, Ec, n + F(1), F'(1), Θ(1), Θ'(1).

### Table 7 (24 satır)

Sadece Θ(1), Θ'(1) verilmiş; F(1), F'(1) makalede yok.

- **m etkisi**: m=0,0.2,0.4,0.6
- **Pr etkisi**: Pr=20,21,22
- **n etkisi**: n=3,4.9,5.7,8.6

F(1), F'(1) için `scipy.integrate.solve_bvp` ile BVP sayısal çözümü yapılır. Başarılı olan satırlar veri setine eklenir.

### Veri seti oluşturma (`build_table67_dataset`)

1. Table 6’nın tüm satırları eklenir.
2. Table 7’nin her satırı için `_solve_bvp_wall_values` çağrılır; başarılıysa F(1), F'(1) alınır, Θ makaleden kullanılır.
3. Rastgele karıştırma (`np.random.permutation`).
4. **70 % train**, **15 % validation**, **15 % test** bölünür.

---

## 7. Kolokasyon Noktaları (`sample_batch`)

η ∈ [0, 1] aralığında PDE residual’larının değerlendiği noktalar:

- **İç bölge** [0, 0.79]: düzgün aralık, ~n_eta/2 nokta.
- **Sınır tabakası** [0.8, 1]: logaritmik yoğunluk  
  - ξ ∈ [0, 4] uniform
  - η = 1 − 0.2·exp(−ξ) → η→1’e yaklaştıkça daha yoğun  
  Duvar kayması ve sıcaklık gradyanları bu bölgede değiştiği için yoğun örnekleme kullanılır.

---

## 8. Eğitim: Continuation (`train_continuation`)

### Aşamalar (stages)

Re ve Ha kademeli artırılır:

| Stage | Re | Ha |
|-------|----|----|
| 1 | 1  | 1  |
| 2 | 5  | 3  |
| 3 | 10 | 5  |
| 4 | 30 | 15 |
| 5 | 50 | 20 |
| 6 | 100| 30 |
| 7 | 150| 40 |

Her aşamada diğer parametreler sabit: α=5°, s1=0.1, m=0.1, Pr=21, Ec=0.1, n=3.

### Bir epoch’ta yapılanlar

1. `sample_batch(n_eta=100)` ile η kolokasyon noktaları alınır (mevcut stage’e ait Re, Ha ile).
2. L9, L10, L_bc hesaplanır.
3. **Tüm train verisi** ile L_data (duvar MSE) hesaplanır.
4. `L = L9 + L10 + w_bc·L_bc + w_data·L_data` ile backward + Adam adımı.

### Raporlama

- Her 2000 epoch’ta validation MAPE hesaplanır.
- Her stage sonunda test MAPE raporlanır.

---

## 9. Sayısal Referans (`solve_bvp`)

`scipy.integrate.solve_bvp` ile orijinal 3. mertebe momentum + 2. mertebe enerji ODE sistemi çözülür.

- **y** = [F, F', F'', Θ, Θ']
- **fun**: F''', Θ'' türetilir (makale denklemlerinden).
- **bc**: η=0 ve η=1 sınır koşulları.
- Başlangıç tahmini: F≈1−η², Θ≈0.5+0.5η.

Başarısız çözümler (özellikle yüksek Re/Ha) `None` döner.

---

## 10. Çıktı Fonksiyonları

- **`get_wall_predictions`**: Her parametre seti için (F1, Fp1, Th1, Thp1) ref vs pred + hata yüzdesi.
- **`print_predictions_table`**: Tablo formatında tüm veri için ref/pred karşılaştırması.
- **`eval_wall_mape`**: Validasyon/test verisi üzerinde ortalama MAPE (%).

---

## 11. `main()` Akışı

1. CUDA varsa GPU, yoksa CPU seçilir.
2. PINN modeli oluşturulur.
3. `train_continuation` ile 7 aşamada eğitim (stage başına 5000 epoch).
4. Model `pinn_model.pt` olarak script dizinine kaydedilir.
5. Tüm veri (train+val+test) için `print_predictions_table` ile ref vs pred tablosu yazdırılır.

---

## Dosyalar

| Dosya | Açıklama |
|-------|----------|
| `PINN.py` | Tüm model, veri, eğitim ve raporlama kodu |
| `requirements.txt` | torch, numpy, scipy |
| `pinn_model.pt` | Eğitilmiş model (script çalıştırıldıktan sonra oluşur) |

---

## Kurulum ve Çalıştırma

```bash
cd PINN_JeffreyHamel
pip install -r requirements.txt
python PINN.py
```
