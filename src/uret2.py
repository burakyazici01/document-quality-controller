"""v2 data generation: realistic scene + 6 degradation types, document-detection crop, features.

Run (from the project root):  python -m src.uret2 [number_of_documents]
  data/clean (250 receipts) -> data/degraded_v2/*.jpg  +  results/features_v2.csv

Per document: 1 original + 6 types x 2 severities = 13 images (250 x 13 = 3250).
The order matches the deployment pipeline: scene -> degradation -> document detection + crop
(src/kirp.py) -> features (src/features.py). Leaves the v1 files untouched.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import degrade as dg
from src.features import OZELLIK_ADLARI, goruntu_oku, ozellikleri_hesapla
from src.gercekci import (ARKA_PLANLAR, MAX_FIS_YUKSEKLIK, arka_plan, parlama_gercekci,
                          sahne_olustur)
from src.kirp import MAX_ALAN, MIN_ALAN, fis_kutusu

KOK = Path(__file__).resolve().parent.parent
TOHUM = 4160
JPEG_KALITE = 95
TURLER = ("odak", "hareket", "karartma", "parlama", "egik", "kirisik")
CIKIS = KOK / "data/degraded_v2"


def etiket_ver(siddet):
    return "yeniden_cek" if siddet == "agir" else "kabul"


def fotoyu_kirp(foto):
    """The document-detection step used in deployment; whole photo if not found. (cropped, found)"""
    kutu, oran = fis_kutusu(foto)
    if kutu is not None and MIN_ALAN <= oran <= MAX_ALAN:
        x, y, w, h = kutu
        return foto[y:y + h, x:x + w], True
    return foto, False


def varyant(fis, bg, tur, siddet, tohum):
    """Produces a degraded photo for a single (type, severity)."""
    rng = np.random.default_rng(tohum)
    egik = siddet if tur == "egik" else None
    kirisik = siddet if tur == "kirisik" else None
    foto, kutu = sahne_olustur(fis, bg, rng, egik=egik, kirisik=kirisik)
    if tur == "odak":
        foto = dg.odak_bulaniklik(foto, siddet)
    elif tur == "hareket":
        foto = dg.hareket_bulaniklik(foto, siddet, aci=float(rng.uniform(0, 180)))
    elif tur == "karartma":
        foto = dg.karartma(foto, siddet)
    elif tur == "parlama":
        foto = parlama_gercekci(foto, siddet, kutu, rng)
    return foto


def isle_belge(yol, i, cikis=CIKIS):
    img = goruntu_oku(yol)
    img = cv2.resize(img, None, fx=1000 / img.shape[1], fy=1000 / img.shape[1])
    if img.shape[0] > MAX_FIS_YUKSEKLIK:
        k = MAX_FIS_YUKSEKLIK / img.shape[0]
        img = cv2.resize(img, None, fx=k, fy=k)
    h, w = img.shape[:2]
    rng = np.random.default_rng(TOHUM + i)
    plan = ARKA_PLANLAR[int(rng.integers(len(ARKA_PLANLAR)))]
    bg = arka_plan(int(h * 1.3) + 400, int(w * 1.8), plan, rng)

    belge_id = Path(yol).stem
    kayitlar = []
    secimler = [("yok", "yok")] + [(t, s) for t in TURLER for s in dg.SIDDETLER]
    for j, (tur, siddet) in enumerate(secimler):
        if tur == "yok":
            foto = sahne_olustur(img, bg, np.random.default_rng(TOHUM + 7 * i), None, None)[0]
        else:
            foto = varyant(img, bg, tur, siddet, TOHUM + 1000 * (i + 1) + j)
        kirpik, bulundu = fotoyu_kirp(foto)
        kirpik = cv2.resize(kirpik, None, fx=1000 / kirpik.shape[1], fy=1000 / kirpik.shape[1],
                            interpolation=cv2.INTER_AREA)
        dosya = f"{belge_id}__{tur}_{siddet}.jpg"
        cv2.imwrite(str(cikis / dosya), kirpik, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
        kayit = {"belge_id": belge_id, "bozulma": tur, "siddet": siddet,
                 "etiket": etiket_ver(siddet), "dosya": dosya, "arka_plan": plan,
                 "belge_bulundu": bulundu}
        kayit.update(ozellikleri_hesapla(kirpik))
        kayitlar.append(kayit)
    return kayitlar


def main(n=None):
    CIKIS.mkdir(parents=True, exist_ok=True)
    for eski in CIKIS.glob("*.jpg"):
        eski.unlink()
    temiz = sorted((KOK / "data/clean").glob("*.jpg"))
    if n:
        temiz = temiz[:n]
    print(f"{len(temiz)} documents x 13 = {len(temiz) * 13} images will be generated")
    sonuc = Parallel(n_jobs=-2, verbose=5)(
        delayed(isle_belge)(y, i) for i, y in enumerate(temiz))
    df = pd.DataFrame([k for belge in sonuc for k in belge])
    assert df[OZELLIK_ADLARI].notna().all().all()
    df.to_csv(KOK / "results/features_v2.csv", index=False)
    print(f"results/features_v2.csv written {df.shape}")
    print(df["etiket"].value_counts().to_string())
    print("document not found (whole photo used):", int((~df['belge_bulundu']).sum()))
    print(df.groupby("arka_plan")["belge_bulundu"].mean().round(2).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
