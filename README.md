# Ikinci El Arac Fiyat Anomali Dedektoru

Bu proje, ikinci el arac ilanlarinda piyasa disi fiyatlandirmayi tespit etmek
icin gelistirilmis bir yapay zeka uygulamasidir. Sistem; web scraping ile ilan
verisi toplar, veriyi temizler, arac fiyatini tahmin eden bir regresyon modeli
egitir, beklenen fiyat ile gercek fiyat arasindaki sapmaya gore anomali karari
verir ve sonucu Gradio arayuzu uzerinden kullaniciya sunar.

## Projenin Amaci

Ikinci el arac piyasasinda ayni marka-model araclar; yil, kilometre, yakit tipi,
vites ve sehir gibi ozelliklere gore farkli fiyatlanir. Bu projede amac,
bir ilanin fiyatinin benzer araclara gore normal mi, cok ucuz mu yoksa cok
pahali mi oldugunu otomatik olarak belirlemektir.

Uygulama kullanicidan arac bilgilerini alir, once makine ogrenmesi modeli ile
beklenen piyasa fiyatini tahmin eder, sonra girilen fiyat ile tahmini fiyat
arasindaki farki hesaplar. Fark belirlenen esigi asarsa ilan anomali olarak
isaretlenir.

## Kullanilan Teknolojiler

- Python
- pandas, numpy
- scikit-learn
- XGBoost
- SHAP
- BeautifulSoup, requests
- matplotlib
- Gradio
- joblib

## Proje Klasor Yapisi

```text
arac_anomali/
|-- app/
|   `-- app.py
|-- data/
|   |-- raw/
|   |   `-- ilanlar_raw.csv
|   `-- processed/
|       |-- ilanlar_clean.csv
|       `-- ilanlar_scored.csv
|-- models/
|   |-- price_model.pkl
|   |-- isolation_forest.pkl
|   |-- label_encoders.pkl
|   `-- scaler.pkl
|-- reports/
|   `-- figures/
|       |-- anomaly_scatter.png
|       `-- shap_summary.png
|-- src/
|   |-- scraper.py
|   |-- preprocess.py
|   |-- model.py
|   |-- anomaly.py
|   `-- explain.py
`-- README.md
```

## 1. Veri Toplama

Veri toplama islemi `src/scraper.py` dosyasinda yapilir. `ArabamScraper`
sinifi, `arabam.com` uzerindeki ikinci el otomobil ilanlarini marka-model
sayfalarindan toplamak icin kullanilir.

Toplanan temel alanlar:

- marka
- model
- yil
- kilometre
- fiyat
- sehir
- vites
- yakit tipi
- ilan tarihi

Scraper, HTML sayfalarini `requests` ile indirir ve `BeautifulSoup` ile ilan
satirlarini ayrisir. Farkli user-agent degerleri ve sayfalar arasinda bekleme
suresi kullanilarak daha kontrollu veri toplama yapilir.

Ham veri dosyasi:

```text
data/raw/ilanlar_raw.csv
```

Bu projede ham veri setinde 14.550 ilan bulunmaktadir.

## 2. Veri On Isleme

Veri temizleme ve donusturme islemleri `src/preprocess.py` dosyasinda yapilir.
Web scraping ile gelen veri dogal olarak gurultuludur; bu nedenle eksik,
hatali veya gercek disi degerler temizlenmistir.

Uygulanan baslica islemler:

- fiyat, kilometre ve yil alanlari sayisal formata cevrildi
- fiyat veya kilometresi bos ya da sifir olan satirlar silindi
- yil degeri 1990-2026 araliginda tutuldu
- kilometre icin 700.000 ust siniri uygulandi
- fiyat icin 50.000 TL - 5.000.000 TL araligi uygulandi
- `arac_yasi = 2026 - year` ozelligi eklendi
- kategorik alanlar `LabelEncoder` ile sayisal degerlere cevrildi
- kilometre, arac yasi ve fiyat `MinMaxScaler` ile olceklendi

Temizlenmis veri dosyasi:

```text
data/processed/ilanlar_clean.csv
```

Temizlikten sonra veri setinde 546 ilan kalmistir. Bu dususun nedeni,
ham web verisinde eksik kilometre, hatali kilometre ve gecersiz fiyat gibi
kayitlarin fazla olmasidir.

## 3. Fiyat Tahmin Modeli

Fiyat tahmin modeli `src/model.py` dosyasinda egitilir. Bu asamada amac,
bir aracin ozelliklerinden beklenen piyasa fiyatini tahmin etmektir.

Kullanilan ozellikler:

- brand
- model
- year
- arac_yasi
- km
- city
- transmission
- fuel

Hedef degisken:

```text
price
```

Projede iki model karsilastirilmistir:

- XGBoost Regressor
- Random Forest Regressor

Kaydedilen en iyi model `XGBRegressor` olmustur.

Model parametreleri:

```text
n_estimators = 300
max_depth = 6
learning_rate = 0.05
objective = reg:squarederror
random_state = 42
```

XGBoost secilmesinin nedeni, tabular verilerde guclu performans vermesi ve
marka, model, yil, kilometre, yakit tipi gibi degiskenler arasindaki dogrusal
olmayan iliskileri iyi yakalayabilmesidir. Ikinci el arac fiyatlari tek bir
degiskene bagli olmadigi icin agac tabanli ve boosting kullanan bir model bu
problem icin uygundur.

Test sonuclari:

```text
MAE  : 155.741 TL
RMSE : 200.401 TL
R2   : 0.7564
```

Bu sonuclar modelin fiyatlari kusursuz tahmin ettigini degil, piyasa disi
fiyatlari yakalamak icin anlamli bir beklenen fiyat referansi uretebildigini
gosterir.

Egitilen model dosyasi:

```text
models/price_model.pkl
```

## 4. Anomali Tespiti

Anomali tespiti `src/anomaly.py` dosyasinda yapilir. Sistem iki farkli yaklasimi
birlikte kullanir.

Birinci yaklasim fiyat sapmasidir. Model once beklenen fiyati tahmin eder.
Daha sonra gercek fiyat ile tahmini fiyat arasindaki yuzdelik fark hesaplanir:

```text
anomaly_score_pct = (gercek_fiyat - tahmin_fiyat) / tahmin_fiyat * 100
```

Karar kurali:

- fark -25%'ten kucukse: Cok Ucuz
- fark +25%'ten buyukse: Cok Pahali
- fark normal araliktaysa: Normal

Ikinci yaklasim `IsolationForest` modelidir. Bu model, fiyat sapmasi cok buyuk
olmasa bile kilometre, fiyat, arac yasi, vites ve yakit kombinasyonu acisindan
olagandisi duran ilanlari yakalamak icin kullanilir.

IsolationForest ozellikleri:

```text
km, price, arac_yasi, transmission, fuel
```

Modelde `contamination=0.05` kullanilmistir. Bu, veri setinin yaklasik %5'inin
olagandisi olabilecegi varsayimidir.

Skorlanmis veri dosyasi:

```text
data/processed/ilanlar_scored.csv
```

Skorlanan 546 ilanin dagilimi:

```text
Normal       : 498
Cok Degisken : 25
Cok Pahali   : 16
Cok Ucuz     : 7
```

Toplam 48 ilan anomali olarak isaretlenmistir.

## 5. Aciklanabilir Yapay Zeka: SHAP

Modelin neden belirli bir fiyat tahmini yaptigini aciklamak icin `src/explain.py`
dosyasinda SHAP kullanilmistir. SHAP, her bir ozelligin model tahminini ne kadar
ve hangi yonde etkiledigini gosterir.

Ornegin bir ilan icin sistem, fiyat tahminini en cok etkileyen ilk uc ozelligi
bulur ve kullaniciya metinsel olarak gosterir. Bu sayede model sadece sonuc
uretmez, ayni zamanda sonucu hangi ozelliklere dayanarak verdigini de aciklar.

## Reports/Figures Altindaki Gorseller

### 1. `reports/figures/shap_summary.png`

Bu gorsel, fiyat tahmin modelinin genel ozellik onemini gosterir. `src/explain.py`
icindeki `plot_shap_summary()` fonksiyonu ile olusturulur.

Kodun calisma mantigi:

1. Kaydedilmis fiyat modeli `models/price_model.pkl` dosyasindan yuklenir.
2. Temiz veri setindeki model girdileri secilir.
3. `shap.TreeExplainer(model)` ile agac tabanli model icin SHAP aciklayicisi
   olusturulur.
4. Her satir ve her ozellik icin SHAP degerleri hesaplanir.
5. `shap.summary_plot()` ile ozelliklerin fiyat tahminine genel etkisi
   gorsellestirilir.
6. Grafik `reports/figures/shap_summary.png` olarak kaydedilir.

Bu grafik su soruya cevap verir:

```text
Model, fiyat tahmini yaparken genel olarak hangi ozelliklere daha cok dikkat ediyor?
```

Grafikte yukarida yer alan ozellikler model icin daha onemlidir. Noktalarin
saga veya sola gitmesi, ilgili ozelligin tahmini fiyat uzerindeki pozitif ya da
negatif etkisini temsil eder.

### 2. `reports/figures/anomaly_scatter.png`

Bu gorsel, modelin tahmin ettigi fiyat ile gercek fiyat arasindaki iliskiyi
gosterir. `src/explain.py` icindeki `plot_anomaly_scatter()` fonksiyonu ile
olusturulur.

Kodun calisma mantigi:

1. Skorlanmis veri seti `data/processed/ilanlar_scored.csv` dosyasindan okunur.
2. Gercek fiyat ve modelin tahmin ettigi fiyat alinir.
3. Normal ilanlar ve anomali ilanlar farkli renklerle ayrilir.
4. X eksenine tahmin edilen fiyat, Y eksenine gercek fiyat yerlestirilir.
5. Ortaya bir referans cizgisi eklenir. Bu cizgi, tahmin fiyatinin gercek
   fiyata esit oldugu ideal durumu temsil eder.
6. Grafik `reports/figures/anomaly_scatter.png` olarak kaydedilir.

Bu grafik su soruya cevap verir:

```text
Gercek fiyatlar modelin bekledigi fiyatlara ne kadar yakin ve anomaliler nerede yogunlasiyor?
```

Referans cizgisine yakin noktalar normal fiyatlandirmaya daha yakindir. Cizgiden
uzaklasan noktalar ise modelin bekledigi piyasa fiyatindan saptigi icin anomali
olarak degerlendirilebilir.

## 6. Gradio Arayuzu

Kullanici arayuzu `app/app.py` dosyasinda yer alir. Gradio ile hazirlanan bu
arayuzde kullanici arac bilgilerini girer:

- marka
- model
- yakit tipi
- vites
- yil
- kilometre
- fiyat
- sehir

Sistem bu bilgilerle once fiyat tahmini yapar, sonra anomali skorunu hesaplar
ve kullaniciya su bilgileri dondurur:

- sonuc: Normal, Cok Ucuz, Cok Pahali veya Anomali
- tahmin edilen fiyat
- gercek fiyat ile tahmin arasindaki yuzdelik fark
- SHAP tabanli kisa aciklama
- normal/anomali guven degeri

## Kurulum

```bash
pip install -r requirements.txt
```

## Calistirma

```bash
python app/app.py
```

Uygulama varsayilan olarak su adreste calisir:

```text
http://127.0.0.1:7860
```

## Egitim ve Cikti Uretme Komutlari

Veriyi on islemek icin:

```bash
python src/preprocess.py
```

Fiyat tahmin modelini egitmek icin:

```bash
python src/model.py
```

Anomali skorlarini uretmek icin:

```bash
python src/anomaly.py
```

SHAP ve anomali grafiklerini uretmek icin:

```bash
python src/explain.py
```

## Proje Degerlendirmesi

Bu proje yalnizca hazir
bir veri seti uzerinde model egitmekle kalmaz; veri toplama, veri temizleme,
ozellik muhendisligi, regresyon modeli egitimi, anomali tespiti, aciklanabilir
yapay zeka ve web arayuzu adimlarini birlikte icerir.

Gelisim icin eklenebilecek noktalar:

- daha fazla temiz veri toplanabilir
- farkli modellerle daha detayli karsilastirma yapilabilir
- hiperparametre optimizasyonu eklenebilir
- kategorik degiskenler icin LabelEncoder yerine OneHotEncoder veya target
  encoding denenebilir
- model metrikleri ve grafikler sunum raporunda daha ayrintili yorumlanabilir
