"""labels.csv'deki her görüntüden 6 özelliği hesapla, features.csv yaz.

Çalıştırma (proje kökünden): python -m src.ozellik_tablosu

Girdi : results/labels.csv, data/degraded/*.jpg
Çıktı : results/features.csv  (labels sütunları + 6 özellik)
"""
from pathlib import Path

import pandas as pd

from src.features import OZELLIK_ADLARI, ozellikleri_hesapla

KOK = Path(__file__).resolve().parent.parent


def main():
    labels = pd.read_csv(KOK / "results/labels.csv")
    print(f"{len(labels)} görüntü işlenecek")

    satirlar = []
    for i, dosya in enumerate(labels["dosya"], 1):
        satirlar.append(ozellikleri_hesapla(KOK / "data/degraded" / dosya))
        if i % 250 == 0:
            print(f"  {i}/{len(labels)}")

    ozellikler = pd.DataFrame(satirlar, columns=OZELLIK_ADLARI)
    df = pd.concat([labels.reset_index(drop=True), ozellikler], axis=1)
    assert df[OZELLIK_ADLARI].notna().all().all(), "NaN özellik var"
    df.to_csv(KOK / "results/features.csv", index=False)
    print(f"Yazıldı: results/features.csv {df.shape}")
    print(df.groupby("etiket")[OZELLIK_ADLARI].mean().round(4).T.to_string())


if __name__ == "__main__":
    main()
