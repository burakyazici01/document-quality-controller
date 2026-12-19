"""Kural tabanlı kalite kontrolü (baseline).

Kural biçimi: "ozellik < esik" veya "ozellik > esik". Bir görüntü, kurallardan
EN AZ BİRİ tetiklenirse "yeniden çek" olur (OR). Hangi kuralın tetiklendiği
gerekçe olarak döndürülür.

Eşikler SADECE eğitim verisinden seçilir (fit). Seçim açgözlü (greedy):
aday kurallar arasından, mevcut kural kümesine eklenince eğitim F1'ini en çok
artıranı ekler; artış kalmayınca durur.

Kullanım:
    kural = KuralTabanli().fit(X_egitim, y_egitim)   # y: 1 = yeniden çek
    kural.predict(X_test)
    kural.gerekce(X_test.iloc[0])
"""
import json

import numpy as np
import pandas as pd

KUANTILLER = np.arange(0.02, 0.99, 0.02)


def _f1(y, tahmin):
    tp = np.sum(y & tahmin)
    fp = np.sum(~y & tahmin)
    fn = np.sum(y & ~tahmin)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


class KuralTabanli:
    def __init__(self, max_kural=5, min_kazanc=0.005):
        self.max_kural = max_kural
        self.min_kazanc = min_kazanc
        self.kurallar = []  # (ozellik, yon, esik); yon "<" veya ">"

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y).astype(bool)

        adaylar, maskeler = [], []
        for o in X.columns:
            for q in np.unique(np.quantile(X[o], KUANTILLER)):
                for yon in ("<", ">"):
                    m = (X[o] < q) if yon == "<" else (X[o] > q)
                    adaylar.append((o, yon, float(q)))
                    maskeler.append(m.to_numpy())

        secili = np.zeros(len(y), bool)
        en_iyi_f1 = 0.0
        self.kurallar = []
        while len(self.kurallar) < self.max_kural:
            skorlar = [_f1(y, secili | m) for m in maskeler]
            i = int(np.argmax(skorlar))
            if skorlar[i] - en_iyi_f1 < self.min_kazanc:
                break
            self.kurallar.append(adaylar[i])
            secili |= maskeler[i]
            en_iyi_f1 = skorlar[i]
        return self

    def _tetiklenen(self, X):
        X = pd.DataFrame(X)
        sonuc = []
        for o, yon, e in self.kurallar:
            sonuc.append((X[o] < e) if yon == "<" else (X[o] > e))
        return np.column_stack([s.to_numpy() for s in sonuc])

    def predict(self, X):
        """1 = yeniden çek, 0 = kabul."""
        return self._tetiklenen(X).any(axis=1).astype(int)

    def gerekce(self, satir):
        """Tek bir görüntü için (Series/dict) karar ve gerekçe döndürür."""
        satir = pd.DataFrame([dict(satir)])
        tetik = self._tetiklenen(satir)[0]
        nedenler = [f"{o} {yon} {e:.4g} (değer {satir[o].iloc[0]:.4g})"
                    for (o, yon, e), t in zip(self.kurallar, tetik) if t]
        return ("yeniden_cek", nedenler) if nedenler else ("kabul", [])

    def kurallari_yaz(self):
        return [f"{o} {yon} {e:.4g}" for o, yon, e in self.kurallar]

    def kaydet(self, yol):
        with open(yol, "w", encoding="utf-8") as f:
            json.dump(self.kurallar, f, ensure_ascii=False, indent=1)

    @classmethod
    def yukle(cls, yol):
        k = cls()
        with open(yol, encoding="utf-8") as f:
            k.kurallar = [tuple(x) for x in json.load(f)]
        return k
