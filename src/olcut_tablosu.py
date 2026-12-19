"""Tüm görüntüleri ölç, tabloya yaz, en net N tanesini data/clean'e kopyala.

Çalıştırma (proje kökünden): python -m src.olcut_tablosu
"""
import glob
import os
import shutil
from pathlib import Path

import pandas as pd

from src.features import ara_ton_orani, olcutleri_hesapla

KOK = Path(__file__).resolve().parent.parent
EN_NET_SAYISI = 250
# Bu orandan düşük ara tona sahip (binarize) görüntüler seçime girmez.
MIN_ARA_TON = 0.2
# Dekodlanırken "bad Huffman code" veren, görüntüsü bozuk dosyalar.
BOZUK = {"X51006913019.jpg"}


def main():
    yollar = sorted(glob.glob(str(KOK / "data/raw/**/img/*.jpg"), recursive=True))
    yollar = [y for y in yollar if os.path.basename(y) not in BOZUK]
    print(f"{len(yollar)} görüntü ölçülecek ({len(BOZUK)} bozuk dosya hariç)")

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
    assert df["dosya"].is_unique, "Aynı ada sahip dosyalar var, kopyalama ezer"

    (KOK / "results").mkdir(exist_ok=True)
    df.to_csv(KOK / "results/olcutler.csv", index=False)

    temiz = KOK / "data/clean"
    temiz.mkdir(parents=True, exist_ok=True)
    for eski in temiz.glob("*.jpg"):  # önceki çalıştırmanın kopyalarını sil
        eski.unlink()
    adaylar = df[df["ara_ton"] >= MIN_ARA_TON]
    print(f"Binarize elenen: {len(df) - len(adaylar)}, aday: {len(adaylar)}")
    for yol in adaylar["yol"].head(EN_NET_SAYISI):
        shutil.copy(yol, temiz)

    print(f"Hatalı dosya: {len(hatalar)}", *hatalar[:5], sep="\n")
    print(df[["netlik", "parlaklik", "kontrast"]].describe().round(1))
    print(f"{EN_NET_SAYISI} görüntü {temiz} içine kopyalandı")


if __name__ == "__main__":
    main()
