# Document Image Quality Control

A Python project that looks at a photo of a document and says **"accept"** or **"retake"**, and explains why (MTH416 term project). The goal is to catch an unreadable document at capture time, before it enters a digital application system.

Three methods are compared: rule-based thresholds (baseline), Logistic Regression and Random Forest. The methods are developed on **synthetically degraded receipt images** and only **tested on real phone photos**. There is also a desktop GUI that loads a photo and shows the result.

> Code identifiers, column names, result files and figure labels are in Turkish (the language of the course). See the [glossary](#glossary-of-turkish-terms) below.

## Method

```
SROIE receipts -> sharpest 250 -> synthetic degradation -> document detection + crop -> 9 features -> rules / LR / RF -> evaluation -> real photo test
```

1. **Clean images:** All receipts in SROIE v2 are resized to 1000 px width and their sharpness (Laplacian variance), brightness and contrast are measured. Scans thresholded to pure black and white are removed. The sharpest 250 images are selected.
2. **Synthetic degradation, two versions:**
   - **v1:** 4 types (defocus blur, motion blur, darkening, simple glare) x mild/severe, on top of the white scan. 250 x 9 = 2250 images.
   - **v2:** realistic scene. The receipt is placed, rotated, on different backgrounds (wood-like, gray, dark, fabric); 6 types (defocus, motion, darkening, realistic glare, **skew**, **wrinkles**) x mild/severe. 250 x 13 = 3250 images.

   The label rule is based on **readability**: original and mildly degraded = accept, severely degraded = retake.
3. **Document detection and cropping** (`src/kirp.py`): The bright paper is separated from the dark background with an Otsu threshold and cropped. It assumes paper/background contrast (does not work on a white surface).
4. **Features (9):** sharpness, brightness, contrast, share of over-bright pixels, share of over-dark pixels (threshold 80), edge density, and three cell-based features that catch glare (brightest block, ink density).
5. **Models:** Rule-based (thresholds are selected automatically from training data and produce a reason), `StandardScaler + LogisticRegression`, `RandomForestClassifier`.
6. **Evaluation:** Document-grouped 5-fold cross-validation (`GroupKFold`, `groups=belge_id`). The clean and degraded versions of the same document never appear in both training and test (prevents data leakage).

## Results

Positive class = retake. Accuracy values:

| Method | Synthetic v1 (CV) | Synthetic v2 (CV) |
|---|---|---|
| Rule-based | 0.901 | 0.709 |
| Logistic Regression | 0.868 | 0.811 |
| Random Forest | 0.969 | 0.925 |

v2 is a harder dataset, so the synthetic scores are lower. With only the first 6 features of the plan, the v1 results are: rules 0.870, LR 0.804, RF 0.940.

### Real phone photos (19 receipts, 50 photos, 25 accept / 25 retake)

Labels were given by looking at each photo, without seeing the model output. The models were trained on synthetic data only.

| Method | v1, raw on wood | v1, document cropped | v2, document cropped |
|---|---|---|---|
| Rule-based | 0.66 | 0.76 | 0.68 |
| Logistic Regression | 0.60 | 0.82 | 0.84 |
| Random Forest | 0.66 | 0.72 | 0.72 |

- **Background effect:** When a receipt on a wooden surface is measured without cropping, the wood texture distorts the sharpness and darkness features; cropping the document improves accuracy for all three methods.
- **Ranking is right, threshold is shifted:** On real data the models' AUC is high (v1 cropped: LR 0.95, RF 0.93; v2: LR 0.93, RF 0.83), so they largely know which photo is worse; but the decision boundary learned from synthetic data does not transfer to real photos.
- **The v2 evaluation is not independent:** The v2 degradation types and backgrounds were chosen after looking at the v1 errors on the real test. v1 results are an independent test, v2 results may be optimistic. In v2 glare is now caught (RF 5/5); wrinkled and skewed receipts are still largely missed.
- **Small sample:** On 50 photos the 95% confidence interval is about ±0.11 (about 0.69-0.90 for LR 0.82). Differences between methods are not statistically significant.

Detailed plots and tables are in `results/`. The real test photos are not in this repository because they contain personal information; only aggregate results are shared.

## Visual examples

The images below are synthetically generated from SROIE receipts (no personal data). The notebooks are saved with their outputs.

**v1: degradations on a white scan** (defocus, motion, darkening, glare; severe version)

| Original | Defocus | Motion | Darkening | Glare |
|---|---|---|---|---|
| ![](docs/gorseller/a_orijinal.jpg) | ![](docs/gorseller/a_odak.jpg) | ![](docs/gorseller/a_hareket.jpg) | ![](docs/gorseller/a_karartma.jpg) | ![](docs/gorseller/a_parlama.jpg) |

**v2: realistic scene** (background, skew, wrinkles, realistic glare)

| Background | Skew | Wrinkles | Glare |
|---|---|---|---|
| ![](docs/gorseller/b_sahne.jpg) | ![](docs/gorseller/b_egik.jpg) | ![](docs/gorseller/b_kirisik.jpg) | ![](docs/gorseller/b_parlama.jpg) |

![v2 degradation examples](docs/gorseller/bozulma_v2.png)

Feature x degradation separating power (AUC):

![AUC](docs/gorseller/auc.png)

## Limitations

- The degradations are synthetic. Real photos have combined degradations, paper texture and lighting differences; skewed and wrinkled receipts in particular are not caught by the models.
- Document detection depends on background contrast; it cannot find the receipt on a white table.
- Labels were given by readability; in "severe darkening" images the text can still be read by eye. In some "severe glare" images the text may be only slightly erased (label noise).
- The 250 clean images were selected only by sharpness; a few have stamps, handwriting or a dark background. Several receipts come from the same store.
- The extra glare features and the `over-dark` threshold were chosen by looking at the evaluation data.
- Real test: labelled by one person, one phone, one table, 19 receipts.
- Only receipt images were used; generalisation to other document types was not tested.

## Installation

Python 3.10 or later.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Running

The images are not in the repository (`data/` is in `.gitignore`). Download SROIE v2 and extract it into `data/raw/`, then from the project root, in order:

```bash
python -m src.olcut_tablosu     # measure, copy the sharpest 250 into data/clean/
python -m src.uret              # v1: degraded images + results/labels.csv
python -m src.ozellik_tablosu   # v1: results/features.csv
python -m src.uret2             # v2: realistic scene, cropping, results/features_v2.csv
# run notebooks/03_eda, 04_kural, 05_model (v1) and 06_model_v2 in order
python -m src.kirp              # crop the real photos in data/real -> data/real_kirpik
python -m src.gercek_test data/real_kirpik
python -m src.arayuz            # GUI: load a photo and test it
python -m src.tek_foto data/real/ornek.jpg   # single photo, command line
```

To run the real test, put your own photos in `data/real/`. The columns of `data/real/labels.csv` are `dosya, etiket, bozulma_turu` (etiket: `kabul` = accept / `yeniden_cek` = retake).

## Folder structure

```
data/        (not in the repo) raw (SROIE), clean (250), degraded (v1), degraded_v2, real (your own phone photos), real_kirpik
src/         degrade.py, gercekci.py, features.py, kirp.py, rules.py, uret.py, uret2.py, gercek_test.py, arayuz.py ...
notebooks/   01 first measures, 02 degradation, 03 EDA, 04 rules, 05 models (v1), 06 models v2
docs/        README images
results/     plots, tables, saved models (v1 and _v2)
```

## Glossary of Turkish terms

| Turkish | English |
|---|---|
| kabul | accept |
| yeniden çek / yeniden_cek | retake |
| belge_id | document id |
| bozulma, siddet (hafif / agir) | degradation, severity (mild / severe) |
| odak, hareket, karartma, parlama, egik, kirisik | defocus, motion blur, darkening, glare, skew, wrinkles |
| netlik, parlaklik, kontrast | sharpness, brightness, contrast |
| asiri_parlak, asiri_karanlik | over-bright share, over-dark share |
| kenar_yogunlugu | edge density |
| parlak_blok_max | brightest block |
| murekkep_min_oran, murekkep_bos_hucre | minimum ink-density ratio, share of ink-empty cells |
| kural tabanlı / KuralTabanli | rule-based |
| gercek_test, kirp | real test, crop |
| ahsap, gri, koyu, kumas | wood, gray, dark, fabric (backgrounds) |

## Data source and license

- **Dataset:** [SROIE datasetv2](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2) (Kaggle, uploaded by Urban Knupleš), an edited version of the ICDAR 2019 SROIE competition dataset; 973 scanned receipts.
- **License:** The Kaggle page lists the license as "Other (specified in description)"; the description names no specific license, only stating that the data does not belong to the uploader and that the original owners are the competition organisers. The data was used in this project for educational purposes only, and the original images are not distributed in this repository (some plots in `results/` contain example receipt images).
- **Citation:** Huang, Z., Chen, K., He, J., Bai, X., Karatzas, D., Lu, S., & Jawahar, C. V. (2019). ICDAR2019 competition on scanned receipt OCR and information extraction. *2019 International Conference on Document Analysis and Recognition (ICDAR)*. https://doi.org/10.1109/ICDAR.2019.00244
- The real test photos were taken by the project owner and are not shared in this repository for privacy reasons.

## AI assistance disclosure

AI assistance (Anthropic Claude) was used in preparing this project.
