"""data/clean'deki her fişten 4 bozulma x 2 şiddet üret, labels.csv yaz.

Çalıştırma (proje kökünden): python -m src.uret

Çıktı:
  data/degraded/<belge_id>__<bozulma>_<siddet>.jpg   (orijinal: __yok_yok)
  results/labels.csv  (belge_id, bozulma, siddet, etiket, dosya)

Kurallar:
  - Her görüntü önce 1000 px genişliğe getirilir (projenin sabit genişlik kuralı).
  - Orijinal de aynı yoldan geçer (yeniden boyut + JPEG), böylece "temiz" ile
    "bozuk" arasındaki fark sadece bozulmadır, JPEG sıkıştırması değil.
  - Etiket: orijinal ve hafif -> kabul, ağır -> yeniden çek (okunabilirlik ölçütü).
  - Rastgelelik (parlama konumu, hareket açısı) sabit tohumla tekrarlanabilir.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import degrade as dg

KOK = Path(__file__).resolve().parent.parent
HEDEF_GENISLIK = 1000
JPEG_KALITE = 95
TOHUM = 416


def etiket_ver(siddet):
    return "yeniden_cek" if siddet == "agir" else "kabul"


def bozulmus_uret(img, tur, siddet, rng):
    if tur == "hareket":
        return dg.hareket_bulaniklik(img, siddet, aci=float(rng.uniform(0, 180)))
    if tur == "parlama":
        return dg.parlama(img, siddet, rng=rng)
    return dg.bozulma_uygula(img, tur, siddet)


def main():
    temiz = sorted((KOK / "data/clean").glob("*.jpg"))
    cikis = KOK / "data/degraded"
    cikis.mkdir(parents=True, exist_ok=True)
    for eski in cikis.glob("*.jpg"):  # önceki çalıştırmayı temizle
        eski.unlink()
    print(f"{len(temiz)} temiz görüntü işlenecek")

    kayitlar = []
    for i, yol in enumerate(temiz, 1):
        img = cv2.imread(str(yol))
        if img is None:
            raise ValueError(f"Görüntü okunamadı: {yol}")
        img = cv2.resize(img, None, fx=HEDEF_GENISLIK / img.shape[1],
                         fy=HEDEF_GENISLIK / img.shape[1])
        belge_id = yol.stem
        rng = np.random.default_rng(TOHUM + i)

        varyantlar = [("yok", "yok", img)]
        for tur in dg.BOZULMALAR:
            for siddet in dg.SIDDETLER:
                varyantlar.append((tur, siddet, bozulmus_uret(img, tur, siddet, rng)))

        for tur, siddet, goruntu in varyantlar:
            dosya = f"{belge_id}__{tur}_{siddet}.jpg"
            cv2.imwrite(str(cikis / dosya), goruntu,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
            kayitlar.append({"belge_id": belge_id, "bozulma": tur,
                             "siddet": siddet, "etiket": etiket_ver(siddet),
                             "dosya": dosya})
        if i % 50 == 0:
            print(f"  {i}/{len(temiz)}")

    df = pd.DataFrame(kayitlar)
    (KOK / "results").mkdir(exist_ok=True)
    df.to_csv(KOK / "results/labels.csv", index=False)
    print(f"{len(df)} görüntü yazıldı -> {cikis}")
    print(df["etiket"].value_counts().to_string())
    print(df.groupby(["bozulma", "siddet"]).size().to_string())


if __name__ == "__main__":
    main()
