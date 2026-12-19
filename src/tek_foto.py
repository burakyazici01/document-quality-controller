"""Show the decision and reasons of the three methods for a single photo.

Run (from the project root): python -m src.tek_foto data/real/ornek.jpg
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.features import OZELLIK_ADLARI, ozellikleri_hesapla
from src.rules import KuralTabanli

KOK = Path(__file__).resolve().parent.parent
KARAR = {0: "ACCEPT", 1: "RETAKE"}


def main(yol):
    X = pd.DataFrame([ozellikleri_hesapla(yol)])[OZELLIK_ADLARI]
    kural = KuralTabanli.yukle(KOK / "results/kural.json")
    lr = joblib.load(KOK / "results/model_lr.joblib")
    rf = joblib.load(KOK / "results/model_rf.joblib")

    print(f"File: {yol}\n")
    karar, nedenler = kural.gerekce(X.iloc[0])
    print(f"Rule-based          : {'RETAKE' if karar == 'yeniden_cek' else 'ACCEPT'}")
    for n in nedenler:
        print(f"                      reason: {n}")
    print(f"Logistic Regression : {KARAR[int(lr.predict(X)[0])]}  "
          f"(retake probability {lr.predict_proba(X)[0, 1]:.2f})")
    print(f"Random Forest       : {KARAR[int(rf.predict(X)[0])]}  "
          f"(retake probability {rf.predict_proba(X)[0, 1]:.2f})")
    print("\nFeatures:")
    print(X.iloc[0].round(4).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.tek_foto <photo_path>")
    main(sys.argv[1])
