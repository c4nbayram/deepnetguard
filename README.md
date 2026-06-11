# DeepNetGuard — Derin Öğrenme Tabanlı Ağ Saldırı Tespit Sistemi

## Proje Hakkında

Bu proje, derin öğrenme yöntemlerini ağ güvenliği alanına uyguladığım bir saldırı tespit sistemi (Intrusion Detection System — IDS) çalışmasıdır. Uzun süredir **siber güvenliğe** karşı kişisel bir ilgim var; özellikle saldırıların ağ trafiğinde bıraktığı izlerin makine öğrenmesiyle nasıl yakalanabileceği beni en çok merak ettiren konulardan biri oldu. Bu merakı somut bir çalışmaya dönüştürmek için, gerçek bir kıyaslama veri seti olan **NSL-KDD** üzerinde beş farklı derin öğrenme modelini eğitip karşılaştırdım ve en başarılı modeli gerçek ağ trafiği üzerinde çalışan bir prototiple test ettim.

Proje iki ana parçadan oluşur:

- **Eğitim ve değerlendirme tarafı:** NSL-KDD verisini işleyen, beş modeli eğiten, doğruluk/precision/recall gibi metrikleri ve grafikleri üreten komut satırı araçları.
- **Canlı IDS tarafı:** Eğitilen modeli kullanarak gerçek ağ paketlerini yakalayan ve her paketi *normal* veya *saldırı* olarak sınıflandıran menü tabanlı bir terminal uygulaması.

## Temel Özellikler

- **Beş model mimarisi:** Aynı koşullarda eğitilip karşılaştırılan DNN, ResNet, LSTM, Self-Attention ve 1D-CNN modelleri
- **Otomatik değerlendirme:** Her model için doğruluk, precision/recall/F1, karmaşıklık matrisi ve eğitim grafiği üretimi
- **Dengesiz veriyle başa çıkma:** Sınıf ağırlıkları, Focal Loss ve yeniden örnekleme (oversample/undersample)
- **Model karşılaştırma aracı:** Tüm modellerin sonuçlarını tek tabloda ve grafikte gösteren script
- **Canlı saldırı tespiti:** Scapy/Npcap ile gerçek paket yakalama ve anlık sınıflandırma
- **Akıllı ön filtre:** Bilinen güvenli trafiği eleyerek yanlış pozitif oranını düşürme
- **Paket kaydı:** Tüm analiz sonuçlarının `paketler.txt` dosyasına raporlanması
- **Tekrar üretilebilirlik:** Eğitimdeki normalizasyonun (`scaler.pkl`) canlı sistemde birebir kullanılması

## Teknoloji Stack

| Teknoloji | Versiyon | Amaç |
|-----------|----------|------|
| Python | 3.9+ (test: 3.13) | Programlama dili |
| PyTorch | 2.0+ | Derin öğrenme framework'ü |
| scikit-learn | 1.3+ | Ön işleme, metrikler, scaler |
| pandas / numpy | 2.0+ / 1.24+ | Veri işleme |
| matplotlib / seaborn | 3.7+ / 0.12+ | Görselleştirme |
| Scapy | 2.5+ | Ağ paketi yakalama |
| Npcap | — | Windows paket yakalama sürücüsü |

## Veri Seti

Çalışmada [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) veri seti kullanılır. NSL-KDD, klasik KDD'99 setindeki tekrar eden kayıtların temizlenmiş hâlidir ve IDS çalışmalarında yaygın bir kıyaslama veri setidir.

- `proje/KDDTrain+.txt` — eğitim kümesi
- `proje/KDDTest+.txt` — test kümesi (22.544 kayıt)

Her kayıt **41 öznitelik**, bir **etiket** ve bir **zorluk seviyesi** içerir. Bu çalışmada zorluk seviyesi kullanılmaz ve etiketler ikili biçime indirgenir: `normal` olanlar **normal**, diğer tüm saldırı türleri (DoS, Probe, R2L, U2R) **attack** sayılır.

> **Teknik not:** Etiketler `LabelEncoder` ile alfabetik kodlanır; yani `attack = 0`, `normal = 1`. Hem eğitim hem canlı sistem bu sırayı tutarlı kullanır.

## Model Mimarileri

Tüm modeller ortak bir fabrika fonksiyonu (`get_model`) üzerinden oluşturulur; böylece eğitim ve canlı sistem aynı arayüzü paylaşır.

| Model | Açıklama |
|-------|----------|
| **simple_dnn** | Tam bağlı katmanlardan oluşan temel (baseline) sinir ağı |
| **resnet_ids** | Artık bağlantılar (residual connections) içeren derin ağ |
| **lstm_ids** | Öznitelikleri dizi olarak işleyen LSTM tabanlı yinelemeli ağ |
| **attention_ids** | Çok başlı öz-dikkat (multi-head self-attention) kullanan Transformer esinli mimari |
| **cnn1d_ids** | 1 boyutlu evrişim uygulayan ve **en yüksek başarımı veren** model |

## Sonuçlar

NSL-KDD test kümesi (22.544 örnek) üzerinde, ikili sınıflandırma sonuçları:

| Model | Doğruluk | F1 (makro) | Precision | Recall |
|-------|:--------:|:----------:|:---------:|:------:|
| **cnn1d_ids** (en iyi) | **%88.60** | **0.883** | 0.886 | 0.886 |
| attention_ids | %84.22 | 0.842 | 0.871 | 0.842 |
| lstm_ids | %82.84 | 0.828 | 0.863 | 0.828 |
| simple_dnn | %82.74 | 0.827 | 0.861 | 0.827 |
| resnet_ids | %81.28 | 0.813 | 0.852 | 0.813 |

En başarılı model **1D-CNN (`cnn1d_ids`)** olduğundan canlı sistem varsayılan olarak bu modeli kullanır. Her modelin karmaşıklık matrisi, eğitim grafiği ve sayısal sonuçları `proje/results/<model_adı>/` altında bulunur. Karşılaştırma tablosu/grafiği `proje/results/model_comparison.png` dosyasındadır.

## Proje Yapısı

```
deepnetguard/
├── README.md
├── LICENSE
├── .gitignore
└── proje/
    ├── model.py                     # 5 model mimarisi + get_model() fabrikası
    ├── data.py                      # NSL-KDD yükleme, ön işleme, dengeleme, scaler
    ├── engine.py                    # Trainer, FocalLoss, metrikler, grafikler
    ├── train.py                     # Eğitim arayüzü (komut satırı)
    ├── compare_models.py            # Modelleri karşılaştıran tablo + grafik
    ├── canli_sistem_npcap.py        # Canlı IDS (gerçek zamanlı tespit, menü)
    ├── packet_capture.py            # Scapy/Npcap paket yakalama + öznitelik çıkarımı
    ├── requirements.txt             # Bağımlılıklar
    ├── scaler.pkl                   # Eğitimde kaydedilen StandardScaler
    ├── KDDTrain+.txt / KDDTest+.txt # NSL-KDD veri seti
    ├── Derin_Ogrenme_Projesi.ipynb  # Çalışmanın geliştirildiği Jupyter notebook'u
    └── results/                     # Her model: *_best.pt, grafikler, metrikler
        ├── cnn1d_ids/
        ├── attention_ids/
        ├── lstm_ids/
        ├── resnet_ids/
        └── simple_dnn/
```

> Geliştirme süreci `Derin_Ogrenme_Projesi.ipynb` not defterinde yürütülmüş, ardından kod komut satırından çalıştırılabilir modüllere (`model.py`, `data.py`, `engine.py`, `train.py`) ayrıştırılmıştır.

### Önemli Dosyalar

| Dosya | Açıklama |
|-------|----------|
| `proje/model.py` | Beş model mimarisi ve model seçimi |
| `proje/data.py` | NSL-KDD ön işleme, kategorik kodlama, normalizasyon |
| `proje/engine.py` | Eğitim döngüsü, kayıp fonksiyonları, değerlendirme |
| `proje/train.py` | Eğitimi başlatan komut satırı aracı |
| `proje/canli_sistem_npcap.py` | Gerçek zamanlı IDS uygulaması |
| `proje/scaler.pkl` | Canlı sistemin kullandığı normalizasyon nesnesi |

## Kurulum

### Ön Koşullar

- Python 3.9 veya üzeri (geliştirme/test ortamı: Python 3.13)
- Canlı IDS kullanılacaksa: [Npcap](https://npcap.com) ("WinPcap API-compatible mode" işaretli) ve yönetici yetkisi

### Adım 1: Repository'i İndir

```bash
git clone https://github.com/c4nbayram/deepnetguard.git
cd deepnetguard/proje
```

### Adım 2: Sanal Ortam Oluştur (Önerilir)

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

> **PowerShell uyarısı:** "script çalıştırma engellendi" hatası alırsanız bir kerelik:
> `Set-ExecutionPolicy -Scope Process -Bypass`

### Adım 3: Bağımlılıkları Yükle

```bash
pip install -r requirements.txt
```

## Çalıştırma ve Kullanım

> Tüm komutlar `proje/` klasörü içinden çalıştırılır. Modeller depoyla birlikte **önceden eğitilmiş** olarak geldiği için, yalnızca denemek istiyorsanız yeniden eğitime gerek yoktur.

### 1. Hazır Sonuçları Görüntüleme

```bash
python compare_models.py
```

Tüm modellerin sonuç tablosunu yazdırır ve `results/model_comparison.png` grafiğini üretir.

### 2. Model Eğitimi (İsteğe Bağlı)

```bash
# Tek model:  python train.py <model_adı> [epoch] [patience]
python train.py cnn1d_ids 30 10

# Varsayılan ayarlarla (20 epoch):
python train.py resnet_ids

# Tüm modelleri sırayla eğit:
python train.py all 15
```

Kullanılabilir modeller: `simple_dnn`, `resnet_ids`, `lstm_ids`, `attention_ids`, `cnn1d_ids`.

Eğitim sonunda her model için `results/<model_adı>/` klasörüne eğitilmiş ağırlıklar (`<model>_best.pt`), karmaşıklık matrisi, eğitim grafiği ve `evaluation_results.json` kaydedilir; `scaler.pkl` güncellenir.

### 3. Canlı IDS Uygulaması

```bash
# Windows: PowerShell'i "Yönetici olarak çalıştır" ile aç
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

İlk denemede **[3] Test Modu** seçilip bir ağ arayüzü belirlenerek 100 paketin sınıflandırılması izlenebilir. Sonuçlar `paketler.txt` dosyasına da yazılır. Kullanılacak model `canli_sistem_npcap.py` içindeki `MODEL_NAME`, yanlış pozitif duyarlılığı ise `RISK_THRESHOLD` (0–1 arası güven eşiği) ile ayarlanabilir.

## Çalışma Mantığı (Kısaca)

**Eğitim akışı:** NSL-KDD verisi → etiketleme (normal/attack) → kategorik kodlama → dengeleme → `StandardScaler` (→ `scaler.pkl`) → model eğitimi (early stopping + LR scheduling) → `results/` altına metrik ve grafikler.

**Canlı IDS akışı:** Gerçek ağ trafiği → Scapy/Npcap ile paket yakalama → 41 öznitelikli vektör → ön filtre (güvenli port/IP/küçük paket eleme) → `scaler.pkl` ile normalizasyon → model tahmini (softmax) → normal/saldırı kararı → ekran uyarısı + `paketler.txt`.

## Güvenlik ve Sorumlu Kullanım

- **Canlı IDS bir prototip/gösterim modülüdür.** NSL-KDD öznitelikleri ağ akışları (flow) üzerinden hesaplanan istatistikler içerir; tek bir paketten bu özniteliklerin tamamı birebir türetilemediği için canlı çıkarım basitleştirilmiştir. Bu yüzden raporlanan başarım **NSL-KDD test kümesi** için geçerlidir; gerçek trafikte sonuçlar veri dağılımı farkından dolayı değişebilir.
- Gerçek bir üretim senaryosu için akış tabanlı öznitelik çıkarımı (ör. CICFlowMeter), eşik kalibrasyonu ve düzenli yeniden eğitim önerilir.
- Bu araç yalnızca **yetkili olduğunuz** ağlarda; savunma, araştırma ve eğitim amacıyla kullanılmalıdır. Ağ paketi yakalama yürürlükteki yasal düzenlemelere tabidir.

## İyileştirme Alanları

- Çok sınıflı tespit (DoS / Probe / R2L / U2R ayrımı)
- Akış tabanlı gerçek öznitelik çıkarımı (CICFlowMeter entegrasyonu)
- Model dosyasıyla birlikte mimari/öznitelik meta verisinin saklanması
- Uyarıların görselleştirildiği bir panel veya REST API

## Lisans

MIT Lisansı — detaylar için [LICENSE](LICENSE) dosyasına bakın.

## Geliştirici

- **Ad:** Bayramcan Özgül
- **E-posta:** canbayram.ozgul@gmail.com
- **GitHub:** [c4nbayram](https://github.com/c4nbayram)

## Destek ve İletişim

Soru veya sorunlarınız için GitHub üzerinde issue açabilir ya da e-posta ile iletişime geçebilirsiniz.

## Amaç

Bu çalışma; veri ön işleme, sınıf dengesizliğiyle başa çıkma, model karşılaştırması ve eğitilen modelin gerçek bir uygulamaya aktarılması gibi uçtan uca bir makine öğrenmesi sürecini bütüncül biçimde örnekler. Asıl amacım, siber güvenliğe olan ilgimi pratik bir mühendislik projesine dönüştürerek, derin öğrenmenin ağ saldırılarının tespitinde nasıl kullanılabileceğini somut olarak göstermektir.

---

*Son Güncelleme: 2026-06-11*
