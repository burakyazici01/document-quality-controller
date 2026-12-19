"""Tek bir fotoğraf için üç yöntemin kararını ve gerekçesini göster.

Çalıştırma (proje kökünden): python -m src.tek_foto data/real/ornek.jpg
Dosya yolunda Türkçe karakter olmamalı (OpenCV Windows'ta okuyamaz).
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.features import OZELLIK_ADLARI, ozellikleri_hesapla
from src.rules import KuralTabanli

KOK = Path(__file__).resolve().parent.parent
KARAR = {0: "KABUL", 1: "YENİDEN ÇEK"}


def main(yol):
    X = pd.DataFrame([ozellikleri_hesapla(yol)])[OZELLIK_ADLARI]
    kural = KuralTabanli.yukle(KOK / "results/kural.json")
    lr = joblib.load(KOK / "results/model_lr.joblib")
    rf = joblib.load(KOK / "results/model_rf.joblib")

    print(f"Dosya: {yol}\n")
    karar, nedenler = kural.gerekce(X.iloc[0])
    print(f"Kural tabanlı       : {'YENİDEN ÇEK' if karar == 'yeniden_cek' else 'KABUL'}")
    for n in nedenler:
        print(f"                      gerekçe: {n}")
    print(f"Logistic Regression : {KARAR[int(lr.predict(X)[0])]}  "
          f"(yeniden çek olasılığı {lr.predict_proba(X)[0, 1]:.2f})")
    print(f"Random Forest       : {KARAR[int(rf.predict(X)[0])]}  "
          f"(yeniden çek olasılığı {rf.predict_proba(X)[0, 1]:.2f})")
    print("\nÖzellikler:")
    print(X.iloc[0].round(4).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Kullanım: python -m src.tek_foto <fotoğraf_yolu>")
    main(sys.argv[1])
