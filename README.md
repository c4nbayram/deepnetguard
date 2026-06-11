# DeepNetGuard — Derin Öğrenme Tabanlı Ağ Saldırı Tespit Sistemi (IDS)

> Bu çalışma, derin öğrenme yöntemlerinin ağ güvenliği alanındaki saldırı tespiti (Intrusion Detection) problemine uygulanmasını konu alan bir öğrenci projesidir. Projede, yaygın bir kıyaslama veri seti olan **NSL-KDD** üzerinde beş farklı derin öğrenme mimarisi eğitilmiş, karşılaştırılmış ve elde edilen en başarılı model, gerçek ağ trafiği üzerinde çalışan bir prototip ile test edilmiştir.

---

## İçindekiler

1. [Giriş ve Amaç](#1-giriş-ve-amaç)
2. [Kullanılan Veri Seti](#2-kullanılan-veri-seti)
3. [Yöntem ve Metodoloji](#3-yöntem-ve-metodoloji)
4. [Model Mimarileri](#4-model-mimarileri)
5. [Deneysel Sonuçlar](#5-deneysel-sonuçlar)
6. [Gerçek Zamanlı Saldırı Tespiti (Canlı IDS)](#6-gerçek-zamanlı-saldırı-tespiti-canlı-ids)
7. [Proje Yapısı](#7-proje-yapısı)
8. [Kurulum](#8-kurulum)
9. [Çalıştırma ve Kullanım](#9-çalıştırma-ve-kullanım)
10. [Sınırlamalar ve Sorumlu Kullanım](#10-sınırlamalar-ve-sorumlu-kullanım)
11. [Sonuç](#11-sonuç)

---

## 1. Giriş ve Amaç

Ağ tabanlı saldırı tespit sistemleri (Network Intrusion Detection System — NIDS), bir ağ üzerindeki trafiği inceleyerek normal davranış ile saldırı davranışını birbirinden ayırmayı amaçlar. Klasik kural tabanlı (imza tabanlı) sistemler, daha önce görülmemiş saldırılara karşı yetersiz kalabilmektedir. Bu çalışmada, ağ trafiğindeki örüntüleri verilerden öğrenebilen **derin öğrenme** yaklaşımlarının bu probleme ne ölçüde katkı sağladığı incelenmiştir.

Projenin başlıca amaçları şunlardır:

- NSL-KDD veri seti üzerinde, ağ akışlarını **normal** ve **saldırı** olarak sınıflandıran modeller geliştirmek,
- Birbirinden farklı beş derin öğrenme mimarisini (DNN, ResNet, LSTM, Self-Attention, 1D-CNN) aynı koşullar altında eğitip nesnel ölçütlerle **karşılaştırmak**,
- Eğitilen en başarılı modeli, gerçek ağ paketlerini yakalayıp anlık sınıflandıran bir **prototip uygulama** ile sergilemek.

---

## 2. Kullanılan Veri Seti

Çalışmada [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) veri seti kullanılmıştır. NSL-KDD, klasik KDD'99 veri setindeki tekrar eden kayıtların temizlenmesiyle elde edilmiş, literatürde IDS çalışmaları için sıkça tercih edilen bir kıyaslama (benchmark) veri setidir.

- `proje/KDDTrain+.txt` — eğitim kümesi
- `proje/KDDTest+.txt` — test kümesi

Her kayıt **41 öznitelik** (özellik), bir **etiket** ve bir **zorluk seviyesi** alanından oluşur. Bu çalışmada zorluk seviyesi alanı kullanılmamış; etiketler ise **ikili (binary)** biçime indirgenmiştir:

- Etiketi `normal` olan kayıtlar → **normal**
- Diğer tüm saldırı türleri (DoS, Probe, R2L, U2R) → **attack**

> **Önemli teknik not:** Etiketleme `LabelEncoder` ile yapıldığında sınıflar alfabetik olarak kodlanır; dolayısıyla `attack = 0`, `normal = 1` olur. Hem eğitim hem de canlı sistem bu sıralamayı tutarlı biçimde kullanır.

---

## 3. Yöntem ve Metodoloji

Veri ön işleme ve model eğitimi adımları aşağıdaki gibidir:

1. **Veri Yükleme ve Etiketleme:** Eğitim ve test kümeleri okunur, etiketler `normal`/`attack` ikili biçimine dönüştürülür.
2. **Kategorik Kodlama:** Metinsel öznitelikler olan `protocol_type`, `service` ve `flag` sütunları sayısal değerlere dönüştürülür. Test kümesinde, eğitimde görülmemiş bir kategori gelirse hata oluşmaması için güvenli bir eşleme uygulanır.
3. **Sınıf Dengeleme:** Veri setindeki sınıf dengesizliğini azaltmak için yeniden örnekleme (oversample / undersample / combined) yöntemleri uygulanabilir.
4. **Normalizasyon:** Öznitelikler `StandardScaler` ile standartlaştırılır. Eğitimde elde edilen scaler, `scaler.pkl` dosyasına kaydedilir ve canlı sistem **birebir aynı** dönüşümü kullanır.
5. **Eğitim:** Modeller Adam optimizasyon algoritması ile eğitilir. Sınıf dengesizliğine karşı **sınıf ağırlıkları** ve isteğe bağlı **Focal Loss** kullanılır. Eğitim sırasında doğrulama başarımına göre **erken durdurma (early stopping)** ve **öğrenme oranı azaltma (learning rate scheduling)** uygulanır; en iyi model otomatik olarak kaydedilir.
6. **Değerlendirme:** Test kümesi üzerinde doğruluk (accuracy), kesinlik (precision), duyarlılık (recall) ve F1 skoru hesaplanır; karmaşıklık matrisi (confusion matrix) ve eğitim geçmişi grafikleri üretilir.

---

## 4. Model Mimarileri

Tüm modeller ortak bir fabrika fonksiyonu (`get_model`) üzerinden oluşturulur; böylece eğitim ve canlı sistem aynı arayüzü paylaşır. Geliştirilen beş mimari şunlardır:

| Model | Açıklama |
|-------|----------|
| **simple_dnn** | Tam bağlı katmanlardan oluşan temel (baseline) derin sinir ağı. |
| **resnet_ids** | Artık bağlantılar (residual connections) içeren, derin ağlarda bilgi akışını kolaylaştıran mimari. |
| **lstm_ids** | Öznitelikleri bir dizi gibi ele alıp LSTM katmanlarıyla işleyen yinelemeli ağ. |
| **attention_ids** | Çok başlı öz-dikkat (multi-head self-attention) mekanizması kullanan Transformer esinli mimari. |
| **cnn1d_ids** | Öznitelikler üzerinde 1 boyutlu evrişim (convolution) uygulayan, bu çalışmada **en yüksek başarımı veren** mimari. |

---

## 5. Deneysel Sonuçlar

Aşağıdaki sonuçlar, **22.544** örnekten oluşan NSL-KDD test kümesi üzerinde elde edilmiştir (ikili sınıflandırma):

| Model | Doğruluk (Accuracy) | F1 (makro) | Kesinlik (ağırlıklı) | Duyarlılık (ağırlıklı) |
|-------|:-------------------:|:----------:|:--------------------:|:----------------------:|
| **cnn1d_ids** (en iyi) | **%88.60** | **0.883** | 0.886 | 0.886 |
| attention_ids | %84.22 | 0.842 | 0.871 | 0.842 |
| lstm_ids | %82.84 | 0.828 | 0.863 | 0.828 |
| simple_dnn | %82.74 | 0.827 | 0.861 | 0.827 |
| resnet_ids | %81.28 | 0.813 | 0.852 | 0.813 |

Elde edilen bulgulara göre **1D-CNN tabanlı model (`cnn1d_ids`)**, hem doğruluk hem de F1 skoru açısından diğer mimarilerden üstün sonuç vermiştir. Bu nedenle canlı sistem varsayılan olarak bu modeli kullanmaktadır.

Her modele ait karmaşıklık matrisi, eğitim grafiği ve sayısal sonuçlar `proje/results/<model_adı>/` klasörü altında bulunmaktadır. Karşılaştırma tablosunu ve grafiğini yeniden üretmek için:

```bash
python compare_models.py
```

---

## 6. Gerçek Zamanlı Saldırı Tespiti (Canlı IDS)

Eğitilen modelin pratikteki davranışını gözlemleyebilmek amacıyla, gerçek ağ trafiğini yakalayıp anlık olarak sınıflandıran bir prototip uygulama geliştirilmiştir (`canli_sistem_npcap.py`). Bu modül:

- **Scapy/Npcap** aracılığıyla ağ paketlerini yakalar,
- Her paketten NSL-KDD ile uyumlu **41 öznitelikli** bir vektör üretir,
- Yaygın olarak normal kabul edilen trafiği (bilinen güvenli portlar, multicast adresleri, çok küçük paketler) bir **ön filtreden** geçirerek yanlış pozitif oranını azaltır,
- Kalan paketleri eğitilmiş model ile sınıflandırır ve şüpheli trafiği hem ekrana hem de `paketler.txt` dosyasına raporlar.

Uygulama, menü tabanlı bir arayüzle çalışır ve kullanıcıya gerçek zamanlı analiz, arayüz listeleme, test modu ve ayarları görüntüleme seçenekleri sunar.

---

## 7. Proje Yapısı

```
deepnetguard/
├── README.md                     # Bu doküman
├── .gitignore
└── proje/
    ├── model.py                  # 5 model mimarisi + get_model() fabrikası
    ├── data.py                   # NSL-KDD yükleme, ön işleme, dengeleme, scaler
    ├── engine.py                 # Trainer, FocalLoss, metrikler, grafikler
    ├── train.py                  # Eğitim arayüzü (CLI)
    ├── compare_models.py         # Modelleri karşılaştıran tablo + grafik
    ├── canli_sistem_npcap.py     # Canlı IDS (gerçek zamanlı tespit, menü)
    ├── packet_capture.py         # Scapy/Npcap paket yakalama + öznitelik çıkarımı
    ├── requirements.txt          # Bağımlılıklar
    ├── scaler.pkl                # Eğitimde kaydedilen StandardScaler
    ├── KDDTrain+.txt             # NSL-KDD eğitim verisi
    ├── KDDTest+.txt              # NSL-KDD test verisi
    ├── Derin_Ogrenme_Projesi.ipynb   # Çalışmanın geliştirildiği Jupyter notebook'u
    └── results/                  # Her model için: *_best.pt, grafikler, metrikler
        ├── cnn1d_ids/
        ├── attention_ids/
        ├── lstm_ids/
        ├── resnet_ids/
        └── simple_dnn/
```

> Geliştirme süreci `Derin_Ogrenme_Projesi.ipynb` not defterinde yürütülmüş; ardından kod, yeniden kullanılabilir ve komut satırından çalıştırılabilir Python modüllerine (`model.py`, `data.py`, `engine.py`, `train.py`) ayrıştırılmıştır.

---

## 8. Kurulum

**Gereksinim:** Python 3.9 veya üzeri (geliştirme ve test ortamı: Python 3.13).

```bash
# 1) Depoyu klonlayın ve proje klasörüne girin
git clone https://github.com/<kullanıcı-adı>/deepnetguard.git
cd deepnetguard/proje

# 2) (Önerilir) Sanal ortam oluşturup etkinleştirin
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3) Bağımlılıkları kurun
pip install -r requirements.txt
```

> **PowerShell uyarısı:** Sanal ortam etkinleştirilirken "script çalıştırma engellendi" hatası alınırsa, bir kerelik şu komut çalıştırılabilir:
> `Set-ExecutionPolicy -Scope Process -Bypass`

**Yalnızca canlı IDS için ek adım:** Gerçek zamanlı paket yakalama kullanılacaksa, işletim sistemine [Npcap](https://npcap.com) kurulmalı ("WinPcap API-compatible mode" seçeneği işaretli) ve uygulama **yönetici** yetkisiyle çalıştırılmalıdır. (Eğitim ve değerlendirme için Npcap **gerekmez**.)

---

## 9. Çalıştırma ve Kullanım

> Aşağıdaki tüm komutlar `proje/` klasörü içinden çalıştırılır.

### 9.1. Hazır Sonuçları Görüntüleme

Modeller önceden eğitilmiş olarak depoyla birlikte gelir. Sonuç tablosunu doğrudan görmek için:

```bash
python compare_models.py
```

### 9.2. Model Eğitimi (İsteğe Bağlı)

Modelleri sıfırdan yeniden eğitmek için:

```bash
# Tek bir model:  python train.py <model_adı> [epoch_sayısı] [patience]
python train.py cnn1d_ids 30 10

# Varsayılan ayarlarla (20 epoch):
python train.py resnet_ids

# Tüm modelleri sırayla eğitmek için:
python train.py all 15
```

Kullanılabilir modeller: `simple_dnn`, `resnet_ids`, `lstm_ids`, `attention_ids`, `cnn1d_ids`.

Eğitim sonunda her model için `results/<model_adı>/` klasörüne; eğitilmiş ağırlıklar (`<model>_best.pt`), karmaşıklık matrisi, eğitim grafiği ve sayısal sonuçlar (`evaluation_results.json`) kaydedilir. `scaler.pkl` de güncellenir.

> **Not:** Canlı IDS uygulamasını çalıştırmak için yeniden eğitim **gerekmez**; hazır modeller bu amaçla yeterlidir.

### 9.3. Canlı IDS Uygulaması

```bash
# Windows'ta PowerShell'i "Yönetici olarak çalıştır" ile açın
python canli_sistem_npcap.py
```

Açılan menü:

```
[1] Gerçek Zamanlı Analiz (Paket Kaydı Açık)
[2] Ağ Arayüzlerini Listele
[3] Test Modu (100 paket)
[4] Ayarları Göster
[5] Paket Kayıt Dosyasını Aç
[6] Çıkış
```

İlk denemede **[3] Test Modu** seçilerek, bir ağ arayüzü seçildikten sonra 100 paketin sınıflandırılması gözlemlenebilir. Tüm analiz sonuçları `paketler.txt` dosyasına da yazılır.

> Kullanılacak model `canli_sistem_npcap.py` içindeki `MODEL_NAME` değişkeniyle, yanlış pozitif duyarlılığı ise `RISK_THRESHOLD` (0–1 arası güven eşiği) ile ayarlanabilir.

---

## 10. Sınırlamalar ve Sorumlu Kullanım

- **Canlı IDS bir gösterim (prototip) modülüdür.** NSL-KDD öznitelikleri, ağ akışları (flow) üzerinden hesaplanan istatistiksel değerler içerir; tek bir paketten bu özniteliklerin tamamı birebir türetilemediği için canlı çıkarım basitleştirilmiştir. Bu nedenle raporlanan başarım değerleri **NSL-KDD test kümesi** için geçerlidir ve gerçek trafikte performans, veri dağılımı farkından dolayı değişebilir.
- Gerçek bir üretim ortamı için akış tabanlı öznitelik çıkarımı (ör. CICFlowMeter), eşik kalibrasyonu ve düzenli yeniden eğitim önerilir.
- Bu araç yalnızca **yetkili olunan** ağlarda; savunma, araştırma ve eğitim amacıyla kullanılmalıdır. Ağ paketi yakalama işlemi yürürlükteki yasal düzenlemelere tabidir.

---

## 11. Sonuç

Bu çalışmada, NSL-KDD veri seti üzerinde beş farklı derin öğrenme mimarisi karşılaştırmalı olarak değerlendirilmiş ve 1D-CNN tabanlı modelin **%88.60 doğruluk** ile en başarılı sonucu verdiği gösterilmiştir. Geliştirilen modüler altyapı sayesinde modeller kolayca yeniden eğitilebilmekte, karşılaştırılabilmekte ve eğitilen model gerçek ağ trafiği üzerinde sınanabilmektedir. Çalışma; veri ön işleme, sınıf dengesizliğiyle başa çıkma, model karşılaştırması ve eğitilen modelin uygulamaya aktarılması gibi uçtan uca bir makine öğrenmesi sürecini bütüncül biçimde örneklemektedir.

---

<sub>NSL-KDD veri seti üzerinde PyTorch ile geliştirilmiştir.</sub>
