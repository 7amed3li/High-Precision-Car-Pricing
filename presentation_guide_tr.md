# 🎓 Sunum ve Savunma Rehberi (Presentation Survival Guide - Türkçe)

## 🗣️ Asansör Konuşması (The "Elevator Pitch")
**Giriş yaparken bu konuşmayı kendinden emin bir şekilde yap:**

> "Hocam/Arkadaşlar, ikinci el araç piyasasındaki en temel sorun **doğru fiyatlandırmadır**. İnsanlar genellikle araçlarını tahminlere veya hislerine göre fiyatlandırıyor, bu da ya satışların durmasına ya da zarara yol açıyor.

> Benim projem, aracın özelliklerine dayanarak **Adil Piyasa Değerini (Fair Market Value)** belirleyen bir **Yapay Zeka Karar Destek Sistemidir (AI Decision Support System)**.

> Basit matematiksel denklemler (Lineer Regresyon) yerine, **XGBoost ve CatBoost** gibi gelişmiş **Makine Öğrenmesi (Machine Learning)** algoritmaları kullandık. Çünkü bu algoritmalar karmaşık ilişkileri anlayabiliyor; örneğin Turbo motorun Porsche marka bir araçta fiyatı çok artırırken, sıradan bir araçta o kadar fark yaratmadığını çözebiliyor.

> Sonuç olarak **%98 Doğruluk (R² Skoru)** oranına ulaştık. Bu sistem, araç galerileri ve sigorta şirketleri için hızlı ve güvenilir bir araç olarak kullanılabilir."

---

## ❓ Beklenen Sorular ve Cevapları (Q&A Cheat Sheet)

### 1. Neden özellikle CatBoost kullandın?
*   **Cevap:** "Çünkü araç verileri çok fazla metin tabanlı kategori (Categorical Data) içeriyor (örneğin: BMW, Audi, Dizel, Benzin). CatBoost, dünyada bu tür verileri işlemek için en iyi optimize edilmiş algoritmadır. Karmaşık ön işlemler (One-Hot Encoding) yapmadan bile çok yüksek doğruluk sağlıyor."

### 2. %98 R² Skoru çok yüksek değil mi? Overfitting (Aşırı Öğrenme) mi var?
*   **Cevap:** "Hayır, bunu kontrol ettik. Modelin veriyi ezberlemediğinden emin olmak için **5 Katlı Çapraz Doğrulama (5-Fold Cross-Validation)** kullandık ve sonuçlar her seferinde tutarlıydı (%95 civarı). Bu, modelin veriyi ezberlemediğini, mantığını anladığını gösterir."

### 3. Bu verileri nereden buldun?
*   **Cevap:** "Bu veriler, gerçek piyasa dinamiklerine dayanan bir **Simülasyon (Synthetic Data)** ile oluşturuldu. Büyük Veri (Big Data) senaryolarını test edebilmek için, karmaşık ve doğrusal olmayan (Non-linear) denklemler kullanarak 100.000 satırlık veri ürettik."

### 4. Random Forest ile Linear Regression arasındaki fark nedir?
*   **Cevap:** "Linear Regression, ilişkinin düz bir çizgi olduğunu varsayar (Motor büyürse fiyat artar). Ancak Random Forest, binlerce karar ağacından (Decision Tree) oluşur ve 'Eğer motor büyükse AMA araç eskiyse VE markası X ise...' gibi karmaşık koşulları anlayabilir."

### 5. Neden 'Auto Select' (Otomatik Seçim) özelliği ekledin?
*   **Cevap:** "Çünkü tek bir model her veri seti için en iyisi olamaz. Auto Select, tüm modelleri otomatik olarak eğitip yarıştırır ve kullanıcı için en başarılı olanı seçer. Bu da uygulamayı daha akıllı ve esnek hale getirir."

---

## 💡 Altın Tavsiyeler (Golden Tips)
1.  **İş Değerini Vurgula (Business Value):** "Bu sadece bir kod değil, sigorta şirketleri ve galeriler için bir üründür" derseniz, hocaların gözünde 'öğrenci' seviyesinden 'mühendis' seviyesine çıkarsınız.
2.  **Görselliği Kullan:** Sunum sırasında "Fiyat Tahmini" (Price Prediction) ekranını veya renkli grafikleri açık tutun. Görüntü her zaman etkileyicidir.
3.  **Zor Sorulardan Kaçış:** Bilmediğiniz bir yerden soru gelirse: "Şu anda odak noktamız X ve Y idi, ancak bahsettiğiniz bu konu **Gelecek Çalışmalar (Future Work)** planımızda yer alıyor." Bu cevap her zaman hayat kurtarır.
