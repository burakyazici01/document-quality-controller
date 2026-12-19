"""Compute the features for every image in labels.csv and write features.csv.

Run (from the project root): python -m src.ozellik_tablosu

Input : results/labels.csv, data/degraded/*.jpg
Output: results/features.csv  (labels columns + features)
"""
from pathlib import Path

import pandas as pd

from src.features import OZELLIK_ADLARI, ozellikleri_hesapla

KOK = Path(__file__).resolve().parent.parent


def main():
    labels = pd.read_csv(KOK / "results/labels.csv")
    print(f"{len(labels)} images to process")

    satirlar = []
    for i, dosya in enumerate(labels["dosya"], 1):
        satirlar.append(ozellikleri_hesapla(KOK / "data/degraded" / dosya))
        if i % 250 == 0:
            print(f"  {i}/{len(labels)}")

    ozellikler = pd.DataFrame(satirlar, columns=OZELLIK_ADLARI)
    df = pd.concat([labels.reset_index(drop=True), ozellikler], axis=1)
    assert df[OZELLIK_ADLARI].notna().all().all(), "NaN feature present"
    df.to_csv(KOK / "results/features.csv", index=False)
    print(f"Written: results/features.csv {df.shape}")
    print(df.groupby("etiket")[OZELLIK_ADLARI].mean().round(4).T.to_string())


if __name__ == "__main__":
    main()
