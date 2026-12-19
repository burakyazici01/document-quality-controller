"""Measure all images, write a table, copy the N sharpest to data/clean.

Run (from the project root): python -m src.olcut_tablosu
"""
import glob
import os
import shutil
from pathlib import Path

import pandas as pd

from src.features import ara_ton_orani, olcutleri_hesapla

KOK = Path(__file__).resolve().parent.parent
EN_NET_SAYISI = 250
# Images with a mid-tone ratio below this (binarized) are not selected.
MIN_ARA_TON = 0.2
# Corrupt files that raise "bad Huffman code" when decoded.
BOZUK = {"X51006913019.jpg"}


def main():
    yollar = sorted(glob.glob(str(KOK / "data/raw/**/img/*.jpg"), recursive=True))
    yollar = [y for y in yollar if os.path.basename(y) not in BOZUK]
    print(f"{len(yollar)} images to measure (excluding {len(BOZUK)} corrupt files)")

    satirlar, hatalar = [], []
    for i, yol in enumerate(yollar, 1):
        try:
            netlik, parlaklik, kontrast = olcutleri_hesapla(yol)
            ara_ton = ara_ton_orani(yol)
        except ValueError as e:
            hatalar.append(str(e))
            continue
        satirlar.append({"dosya": os.path.basename(yol), "yol": yol,
                         "netlik": netlik, "parlaklik": parlaklik,
                         "kontrast": kontrast, "ara_ton": ara_ton})
        if i % 100 == 0:
            print(f"  {i}/{len(yollar)}")

    df = pd.DataFrame(satirlar).sort_values("netlik", ascending=False)
    df = df.reset_index(drop=True)
    assert df["dosya"].is_unique, "Duplicate file names exist, copying would overwrite"

    (KOK / "results").mkdir(exist_ok=True)
    df.to_csv(KOK / "results/olcutler.csv", index=False)

    temiz = KOK / "data/clean"
    temiz.mkdir(parents=True, exist_ok=True)
    for eski in temiz.glob("*.jpg"):  # delete copies from the previous run
        eski.unlink()
    adaylar = df[df["ara_ton"] >= MIN_ARA_TON]
    print(f"Binarized excluded: {len(df) - len(adaylar)}, candidates: {len(adaylar)}")
    for yol in adaylar["yol"].head(EN_NET_SAYISI):
        shutil.copy(yol, temiz)

    print(f"Faulty files: {len(hatalar)}", *hatalar[:5], sep="\n")
    print(df[["netlik", "parlaklik", "kontrast"]].describe().round(1))
    print(f"{EN_NET_SAYISI} images copied into {temiz}")


if __name__ == "__main__":
    main()
