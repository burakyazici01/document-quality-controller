"""Test the three methods on real phone photos (NO training, test only).

Run (from the project root): python -m src.gercek_test [folder]
  folder defaults to data/real  (containing labels.csv: dosya, etiket, bozulma_turu)

Models trained on all the synthetic data are loaded from results/
(05_model.ipynb produces them). Output: results/gercek_test.csv, plus metrics,
confusion matrices and misclassified photos printed to the screen.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src.features import OZELLIK_ADLARI, ozellikleri_hesapla
from src.rules import KuralTabanli

KOK = Path(__file__).resolve().parent.parent


def main(klasor):
    klasor = Path(klasor)
    labels = pd.read_csv(klasor / "labels.csv")
    assert {"dosya", "etiket", "bozulma_turu"} <= set(labels.columns), "labels.csv has wrong columns"
    assert labels["dosya"].is_unique, "labels.csv contains duplicate file names"
    assert labels["etiket"].isin(["kabul", "yeniden_cek"]).all(), "etiket must be kabul / yeniden_cek"
    eksik = [d for d in labels["dosya"] if not (klasor / d).exists()]
    assert not eksik, f"File not found: {eksik[:5]}"
    fazla = sorted(p.name for p in klasor.glob("*.jpg") if p.name not in set(labels["dosya"]))
    if fazla:
        print(f"WARNING: unlabelled photos excluded from the test: {fazla[:5]}")

    X = pd.DataFrame([ozellikleri_hesapla(klasor / d) for d in labels["dosya"]])[OZELLIK_ADLARI]
    y = (labels["etiket"] == "yeniden_cek").astype(int).to_numpy()

    modeller = {
        "Rule-based": KuralTabanli.yukle(KOK / "results/kural.json"),
        "Logistic Regression": joblib.load(KOK / "results/model_lr.joblib"),
        "Random Forest": joblib.load(KOK / "results/model_rf.joblib"),
    }
    sonuc = labels.copy()
    metrikler = {}
    for ad, m in modeller.items():
        t = m.predict(X)
        sonuc[ad] = t
        metrikler[ad] = {"dogruluk": accuracy_score(y, t),
                         "kesinlik": precision_score(y, t, zero_division=0),
                         "duyarlilik": recall_score(y, t, zero_division=0),
                         "f1": f1_score(y, t, zero_division=0)}
        print(f"\n{ad}\n", pd.DataFrame(confusion_matrix(y, t, labels=[0, 1]),
              index=["actual accept", "actual retake"],
              columns=["predicted accept", "predicted retake"]))
    print("\n", pd.DataFrame(metrikler).T.round(3))
    print(f"\n{len(y)} photos, retake ratio {y.mean():.2f}")

    sonuc = pd.concat([sonuc, X.round(4)], axis=1)
    sonuc.to_csv(KOK / "results/gercek_test.csv", index=False)
    for ad in modeller:
        yanlis = sonuc[sonuc[ad] != y]
        print(f"\n{ad}: {len(yanlis)} wrong")
        if len(yanlis):
            print(yanlis[["dosya", "etiket", "bozulma_turu"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else KOK / "data/real")
