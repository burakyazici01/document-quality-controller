"""Synthetic degradations: defocus, motion blur, darkening, glare.

Each function takes (img, siddet) and returns a new image. siddet is "hafif"
(mild) or "agir" (severe). Parameters are initial values, checked by eye.
Label rule: original and mild -> accept, severe -> retake.
"""
import cv2
import numpy as np

SIDDETLER = ("hafif", "agir")

# Mild / severe parameters (updated here once chosen by eye).
ODAK_CEKIRDEK = {"hafif": 5, "agir": 45}        # must be odd (21 was still readable when severe)
HAREKET_UZUNLUK = {"hafif": 7, "agir": 31}
KARARTMA_ALPHA = {"hafif": 0.7, "agir": 0.25}
PARLAMA = {  # ellipse radius (fraction of image width), opacity
    "hafif": {"boy": 0.15, "opaklik": 0.5},
    "agir": {"boy": 0.45, "opaklik": 1.0},  # 0.30/0.9 still left the text readable
}


def _kontrol(siddet):
    if siddet not in SIDDETLER:
        raise ValueError(f"siddet must be one of {SIDDETLER}: {siddet!r}")


def odak_bulaniklik(img, siddet):
    _kontrol(siddet)
    k = ODAK_CEKIRDEK[siddet]
    return cv2.GaussianBlur(img, (k, k), 0)


def hareket_bulaniklik(img, siddet, aci=0):
    """Horizontal (aci=0) motion blur; aci rotates the kernel, in degrees."""
    _kontrol(siddet)
    n = HAREKET_UZUNLUK[siddet]
    cekirdek = np.zeros((n, n), np.float32)
    cekirdek[n // 2, :] = 1.0
    if aci:
        m = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), aci, 1.0)
        cekirdek = cv2.warpAffine(cekirdek, m, (n, n))
    cekirdek /= cekirdek.sum()  # sums to 1: brightness unchanged
    return cv2.filter2D(img, -1, cekirdek)


def karartma(img, siddet):
    _kontrol(siddet)
    return cv2.convertScaleAbs(img, alpha=KARARTMA_ALPHA[siddet], beta=0)


def parlama(img, siddet, merkez=None, rng=None):
    """Adds a blurred white ellipse (lamp reflection).

    If merkez (x, y, as fractions) is not given, it is drawn at random with rng.
    """
    _kontrol(siddet)
    p = PARLAMA[siddet]
    h, w = img.shape[:2]
    if merkez is None:
        rng = rng or np.random.default_rng()
        merkez = (rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75))
    cx, cy = int(merkez[0] * w), int(merkez[1] * h)
    eksenler = (int(p["boy"] * w), int(p["boy"] * w * 0.6))

    maske = np.zeros((h, w), np.uint8)
    cv2.ellipse(maske, (cx, cy), eksenler, 0, 0, 360, 255, -1)
    k = (int(eksenler[0]) // 2) * 2 + 1
    maske = cv2.GaussianBlur(maske, (k, k), 0)

    agirlik = (maske.astype(np.float32) / 255.0 * p["opaklik"])[..., None]
    if img.ndim == 2:
        agirlik = agirlik[..., 0]
    sonuc = img.astype(np.float32) * (1 - agirlik) + 255.0 * agirlik
    return sonuc.clip(0, 255).astype(np.uint8)


BOZULMALAR = {
    "odak": odak_bulaniklik,
    "hareket": hareket_bulaniklik,
    "karartma": karartma,
    "parlama": parlama,
}


def bozulma_uygula(img, tur, siddet):
    return BOZULMALAR[tur](img, siddet)
