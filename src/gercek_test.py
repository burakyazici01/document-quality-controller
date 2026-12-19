"""Gerçek telefon fotoğraflarında üç yöntemi test et (eğitim YOK, sadece test).

Çalıştırma (proje kökünden): python -m src.gercek_test [klasor]
  klasor varsayılan: data/real  (içinde labels.csv: dosya, etiket, bozulma_turu)

Modeller tüm yapay veriyle eğitilmiş olarak results/ içinden yüklenir
(05_model.ipynb bunları üretir). Çıktı: results/gercek_test.csv ve ekrana
metrikler, karışıklık matrisleri ve yanlış sınıflananlar.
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
    assert {"dosya", "etiket", "bozulma_turu"} <= set(labels.columns), "labels.csv sütunları hatalı"
    assert labels["dosya"].is_unique, "labels.csv içinde tekrar eden dosya adı var"
    assert labels["etiket"].isin(["kabul", "yeniden_cek"]).all(), "etiket: kabul / yeniden_cek olmalı"
    eksik = [d for d in labels["dosya"] if not (klasor / d).exists()]
    assert not eksik, f"Dosya bulunamadı: {eksik[:5]}"
    fazla = sorted(p.name for p in klasor.glob("*.jpg") if p.name not in set(labels["dosya"]))
    if fazla:
        print(f"UYARI: etiketsiz fotoğraf var, test dışı kaldı: {fazla[:5]}")

    X = pd.DataFrame([ozellikleri_hesapla(klasor / d) for d in labels["dosya"]])[OZELLIK_ADLARI]
    y = (labels["etiket"] == "yeniden_cek").astype(int).to_numpy()

    modeller = {
        "Kural tabanlı": KuralTabanli.yukle(KOK / "results/kural.json"),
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
              index=["gerçek kabul", "gerçek yeniden çek"],
              columns=["tahmin kabul", "tahmin yeniden çek"]))
    print("\n", pd.DataFrame(metrikler).T.round(3))
    print(f"\n{len(y)} fotoğraf, yeniden çek oranı {y.mean():.2f}")

    sonuc = pd.concat([sonuc, X.round(4)], axis=1)
    sonuc.to_csv(KOK / "results/gercek_test.csv", index=False)
    for ad in modeller:
        yanlis = sonuc[sonuc[ad] != y]
        print(f"\n{ad}: {len(yanlis)} yanlış")
        if len(yanlis):
            print(yanlis[["dosya", "etiket", "bozulma_turu"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else KOK / "data/real")
