"""Separate the receipt from the background in phone photos and crop it (document detection step).

Run (from the project root): python -m src.kirp
  data/real/*.jpg|jpeg  ->  data/real_kirpik/ (same file names, labels.csv is copied)
  For checking, results/kirp_kontrol_*.png is produced (originals with the crop box drawn).

Method (does NOT use the label; the same rule is applied to every photo):
  1. Downscale, blur, split bright (paper) / dark (background) with an Otsu threshold.
  2. Close small gaps (holes in the text), pick the largest bright region.
  3. Take the axis-aligned bounding box of that region (no margin). Perspective is NOT
     corrected: a skewed photo stays skewed; glare/blur is not removed.
If the box is smaller than 8% or larger than 95% of the image it is flagged "suspicious"
and not cropped (the whole image is used); these should be checked by hand.
"""
import shutil
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
ANALIZ_GENISLIK = 600
MIN_ALAN, MAX_ALAN = 0.08, 0.95


def fis_kutusu(img):
    """Returns (x, y, w, h) at the original resolution and the area ratio; None if not found."""
    h0, w0 = img.shape[:2]
    k = ANALIZ_GENISLIK / w0
    kucuk = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gri = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    _, maske = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(maske)
    if n < 2:
        return None, 0.0
    i = 1 + int(np.argmax(ist[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(v / k) for v in ist[i, :4])
    x, y = max(x, 0), max(y, 0)
    w, h = min(w, w0 - x), min(h, h0 - y)
    return (x, y, w, h), (w * h) / (w0 * h0)


def main():
    giris = KOK / "data/real"
    cikis = KOK / "data/real_kirpik"
    cikis.mkdir(exist_ok=True)
    for eski in cikis.glob("*"):
        eski.unlink()
    shutil.copy(giris / "labels.csv", cikis / "labels.csv")

    dosyalar = sorted(p for p in giris.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    kayit = []
    for p in dosyalar:
        img = cv2.imread(str(p))
        kutu, oran = fis_kutusu(img)
        supheli = kutu is None or not (MIN_ALAN <= oran <= MAX_ALAN)
        if supheli:
            sonuc = img
        else:
            x, y, w, h = kutu
            sonuc = img[y:y + h, x:x + w]
        cv2.imwrite(str(cikis / p.name), sonuc, [cv2.IMWRITE_JPEG_QUALITY, 95])
        kayit.append((p.name, img, kutu, oran, supheli))
    print(f"{len(kayit)} photos processed -> {cikis}")
    for ad, _, _, oran, s in kayit:
        if s:
            print(f"  SUSPICIOUS (not cropped): {ad}  area ratio {oran:.2f}")

    # Check images: original + crop box (red)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for parca in range(0, len(kayit), 25):
        grup = kayit[parca:parca + 25]
        fig, axs = plt.subplots(5, 5, figsize=(15, 20))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, (ad, img, kutu, oran, s) in zip(axs.ravel(), grup):
            kucuk = cv2.resize(img, None, fx=400 / img.shape[1], fy=400 / img.shape[1])
            kucuk = cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB)
            if kutu is not None:
                f = 400 / img.shape[1]
                x, y, w, h = (int(v * f) for v in kutu)
                cv2.rectangle(kucuk, (x, y), (x + w, y + h),
                              (255, 0, 0) if not s else (255, 160, 0), 4)
            ax.imshow(kucuk)
            ax.set_title(f"{ad[:-5] if ad.endswith('.jpeg') else ad[:-4]}\narea {oran:.2f}"
                         + (" SUSPICIOUS" if s else ""), fontsize=8,
                         color="red" if s else "black")
        plt.tight_layout()
        plt.savefig(KOK / f"results/kirp_kontrol_{parca // 25 + 1}.png", dpi=70)
        plt.close(fig)


if __name__ == "__main__":
    main()
