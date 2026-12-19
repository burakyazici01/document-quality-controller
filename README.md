# Belge Görüntülerinde Kalite Kontrolü

Bir belge fotoğrafına **"kabul"** ya da **"yeniden çek"** diyen ve gerekçesini söyleyen bir Python projesi (MTH416 dönem projesi). Dijital başvurularda okunamaz bir belgenin sisteme girmesini, çekim anında yakalamayı hedefler.

Üç yöntem karşılaştırılır: kural tabanlı eşikler (baseline), Logistic Regression ve Random Forest. Yöntemler yapay olarak bozulmuş fiş görüntüleriyle geliştirilir, **gerçek telefon fotoğraflarında** sadece test edilir. Fotoğraf yükleyip sonucu gösteren bir masaüstü arayüzü de vardır.

## Yöntem

```
SROIE fişleri -> en net 250 -> yapay bozulma -> belge algılama + kırpma -> 9 özellik -> kural / LR / RF -> değerlendirme -> gerçek fotoğraf testi
```

1. **Temiz görüntüler:** SROIE v2'deki tüm fişler 1000 px genişliğe getirilip netlik (Laplacian varyansı), parlaklık ve kontrast ölçülür. Siyah-beyaza eşiklenmiş taramalar elenir. En net 250 görüntü seçilir.
2. **Yapay bozulma, iki sürüm:**
   - **v1:** 4 tür (odak bulanıklığı, hareket bulanıklığı, karartma, basit parlama) x hafif/ağır, beyaz taramanın üstünde. 250 x 9 = 2250 görüntü.
   - **v2:** gerçekçi sahne. Fiş farklı zeminlere (ahşap benzeri, gri, koyu, kumaş) döndürülerek yerleştirilir; 6 tür (odak, hareket, karartma, gerçekçi parlama, **eğiklik**, **kırışıklık**) x hafif/ağır. 250 x 13 = 3250 görüntü.

   Etiket kuralı **okunabilirliğe** dayanır: orijinal ve hafif bozuk = kabul, ağır bozuk = yeniden çek.
3. **Belge algılama ve kırpma** (`src/kirp.py`): Parlak kağıt koyu zeminden Otsu eşiğiyle ayrılıp kırpılır. Kağıt/zemin kontrastı varsayar (beyaz zeminde çalışmaz).
4. **Özellikler (9):** netlik, parlaklık, kontrast, aşırı parlak piksel oranı, aşırı karanlık piksel oranı (eşik 80), kenar yoğunluğu ve parlamayı yakalamak için üç hücre bazlı özellik (en parlak blok, mürekkep yoğunluğu).
5. **Modeller:** Kural tabanlı (eşikler eğitim verisinden otomatik seçilir ve gerekçe üretir), `StandardScaler + LogisticRegression`, `RandomForestClassifier`.
6. **Değerlendirme:** Belge bazlı 5 katlı çapraz doğrulama (`GroupKFold`, `groups=belge_id`). Aynı belgenin temiz ve bozuk hali asla hem eğitimde hem testte olmaz (veri sızıntısı önlemi).

## Sonuçlar

Pozitif sınıf = yeniden çek. Doğruluk değerleri:

| Yöntem | Yapay v1 (CV) | Yapay v2 (CV) |
|---|---|---|
| Kural tabanlı | 0.901 | 0.709 |
| Logistic Regression | 0.868 | 0.811 |
| Random Forest | 0.969 | 0.925 |

v2 daha zor bir veri seti olduğu için yapay veri skorları düşer. Sadece planın ilk 6 özelliğiyle v1 sonuçları: kural 0.870, LR 0.804, RF 0.940.

### Gerçek telefon fotoğrafları (19 fiş, 50 fotoğraf, 25 kabul / 25 yeniden çek)

Etiketler fotoğrafa bakılarak, modelin sonucu görülmeden verildi. Modeller sadece yapay veriyle eğitildi.

| Yöntem | v1, ahşap zeminde ham | v1, belge kırpılmış | v2, belge kırpılmış |
|---|---|---|---|
| Kural tabanlı | 0.66 | 0.76 | 0.68 |
| Logistic Regression | 0.60 | 0.82 | 0.84 |
| Random Forest | 0.66 | 0.72 | 0.72 |

- **Arka plan etkisi:** Ahşap zeminde fiş kırpılmadan ölçülünce ahşap dokusu netlik ve karanlık özelliklerini bozar; belge kırpınca doğruluk üç yöntemde de artar.
- **Sıralama doğru, eşik kaymış:** Gerçek veride modellerin AUC değeri yüksek (v1 kırpılmış: LR 0.95, RF 0.93; v2: LR 0.93, RF 0.83), yani hangi fotoğrafın daha kötü olduğunu büyük oranda bilirler; ama yapay veriden öğrenilen karar sınırı gerçeğe taşınmaz.
- **v2 değerlendirmesi bağımsız değildir:** v2'nin bozulma türleri ve zeminleri, v1'in gerçek test hatalarına bakılarak seçildi. v1 sonuçları bağımsız test, v2 sonuçları iyimser olabilir. v2'de parlama (RF 5/5) yakalanır hale geldi; kırışık ve eğik fişler hâlâ büyük oranda kaçırılıyor.
- **Küçük örneklem:** 50 fotoğrafta %95 güven aralığı yaklaşık ±0.11'dir (LR 0.82 için yaklaşık 0.69-0.90). Yöntemler arasındaki farklar istatistiksel olarak anlamlı değildir.

Ayrıntılı grafikler ve tablolar `results/` klasöründe. Gerçek test fotoğrafları kişisel bilgi içerdiği için depoya konmamıştır; yalnızca toplu sonuçlar paylaşılmıştır.

## Görsel örnekler

Aşağıdaki görseller SROIE fişlerinden yapay olarak üretilmiştir (kişisel veri içermez). Notebook'lar çıktılarıyla birlikte kayıtlıdır.

**v1: beyaz tarama üzerinde bozulmalar** (odak, hareket, karartma, parlama; ağır sürüm)

| Orijinal | Odak dışı | Hareket | Karartma | Parlama |
|---|---|---|---|---|
| ![](docs/gorseller/a_orijinal.jpg) | ![](docs/gorseller/a_odak.jpg) | ![](docs/gorseller/a_hareket.jpg) | ![](docs/gorseller/a_karartma.jpg) | ![](docs/gorseller/a_parlama.jpg) |

**v2: gerçekçi sahne** (zemin, eğiklik, kırışıklık, gerçekçi parlama)

| Zemin | Eğiklik | Kırışıklık | Parlama |
|---|---|---|---|
| ![](docs/gorseller/b_sahne.jpg) | ![](docs/gorseller/b_egik.jpg) | ![](docs/gorseller/b_kirisik.jpg) | ![](docs/gorseller/b_parlama.jpg) |

![v2 bozulma örnekleri](docs/gorseller/bozulma_v2.png)

Özellik x bozulma ayırma gücü (AUC):

![AUC](docs/gorseller/auc.png)

## Sınırlılıklar

- Bozulmalar yapaydır. Gerçek fotoğrafta bileşik bozulmalar, kağıt dokusu ve ışık farkı vardır; özellikle eğik ve kırışık fişler modellerce yakalanamıyor.
- Belge algılama zemin kontrastına bağlıdır; beyaz masada fişi bulamaz.
- Etiketler okunabilirliğe göre verildi; "karartma ağır" görüntülerinde yazı gözle hâlâ okunabilir. Bazı "ağır parlama" görüntülerinde yazı az silinmiş olabilir (etiket gürültüsü).
- 250 temiz görüntü sadece netliğe göre seçildi; birkaçında damga, el yazısı veya koyu arka plan var. Aynı mağazadan birden çok fiş var.
- Parlama için eklenen özellikler ve `aşırı karanlık` eşiği, değerlendirme verisine bakılarak seçildi.
- Gerçek test: tek kişi etiketledi, tek telefon ve tek masa, 19 fiş.
- Sadece fiş görüntüleri kullanıldı; farklı belge türlerine genellemesi test edilmedi.

## Kurulum

Python 3.10 veya üstü.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

Görüntüler depoda yoktur (`data/` `.gitignore`'dadır). SROIE v2'yi indirip `data/raw/` içine açın, sonra proje kökünden sırayla:

```bash
python -m src.olcut_tablosu     # ölç, en net 250'yi data/clean/ içine kopyala
python -m src.uret              # v1: bozulmuş görüntüler + results/labels.csv
python -m src.ozellik_tablosu   # v1: results/features.csv
python -m src.uret2             # v2: gerçekçi sahne, kırpma, results/features_v2.csv
# notebooks/03_eda, 04_kural, 05_model (v1) ve 06_model_v2 sırayla çalıştırılır
python -m src.kirp              # data/real içindeki gerçek fotoğrafları kırp -> data/real_kirpik
python -m src.gercek_test data/real_kirpik
python -m src.arayuz            # fotoğraf yükleyip test eden arayüz
python -m src.tek_foto data/real/ornek.jpg   # tek fotoğraf, komut satırı
```

Gerçek testi çalıştırmak için kendi fotoğraflarınızı `data/real/` içine koyun. `data/real/labels.csv` sütunları: `dosya, etiket, bozulma_turu` (etiket: `kabul` / `yeniden_cek`).

## Klasör yapısı

```
data/        (depoda yok) raw (SROIE), clean (250), degraded (v1), degraded_v2, real (kendi telefon fotoğraflarınız), real_kirpik
src/         degrade.py, gercekci.py, features.py, kirp.py, rules.py, uret.py, uret2.py, gercek_test.py, arayuz.py ...
notebooks/   01 ilk ölçütler, 02 bozulma, 03 EDA, 04 kural, 05 model (v1), 06 model v2
docs/        README görselleri
results/     grafikler, tablolar, kaydedilmiş modeller (v1 ve _v2)
```

## Veri kaynağı ve lisans

- **Veri seti:** [SROIE datasetv2](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2) (Kaggle, yükleyen: Urban Knupleš), ICDAR 2019 SROIE yarışma veri setinin düzenlenmiş hâli; 973 taranmış fiş.
- **Lisans:** Kaggle sayfasında lisans "Other (specified in description)" olarak belirtilmiştir; açıklamada belirli bir lisans adı yoktur, yalnızca verinin yükleyene ait olmadığı ve asıl sahiplerinin yarışma düzenleyicileri olduğu yazmaktadır. Veri bu projede yalnızca eğitim amacıyla kullanılmış, orijinal görüntüler bu depoda dağıtılmamıştır (`results/` içindeki bazı grafikler örnek fiş görüntüleri içerir).
- **Atıf:** Huang, Z., Chen, K., He, J., Bai, X., Karatzas, D., Lu, S., & Jawahar, C. V. (2019). ICDAR2019 competition on scanned receipt OCR and information extraction. *2019 International Conference on Document Analysis and Recognition (ICDAR)*. https://doi.org/10.1109/ICDAR.2019.00244
- Gerçek test fotoğrafları proje sahibi tarafından çekilmiştir ve gizlilik nedeniyle bu depoda paylaşılmamıştır.

## Yapay zekâ desteği beyanı

Bu projenin hazırlanmasında yapay zekâ desteği (Anthropic Claude) kullanılmıştır.
