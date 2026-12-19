"""Realistic (v2) scene and degradations: background, skew, wrinkles, realistic glare.

In v1 the receipt was a white scan and the degradations were simple. In v2 the
receipt is placed, slightly rotated, on different backgrounds (wood-like, gray
table, dark surface, fabric), skew (perspective) and wrinkles are added, and
glare becomes a soft core plus halo.
Degradations are applied to the photo (background included), as in a real shot.
Label rule as in v1: readability (mild = readable, severe = unreadable).
"""
import cv2
import numpy as np

# no "beyaz" (white): document detection (cropping) assumes paper/background contrast and cannot find a receipt on white.
ARKA_PLANLAR = ("ahsap", "gri", "koyu", "kumas")
MAX_FIS_YUKSEKLIK = 2400


def _gurultu(h, w, sigma, rng):
    """Low-frequency noise field (h, w) with unit variance."""
    kh, kw = h // 8 + 2, w // 8 + 2
    n = rng.standard_normal((kh, kw)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), max(sigma / 8, 0.5))
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n -= n.mean()
    return n / (n.std() + 1e-6)


def arka_plan(h, w, tur, rng):
    """BGR uint8 arka plan."""
    isik = _gurultu(h, w, 400, rng)[..., None]
    ince = rng.standard_normal((h, w, 1)).astype(np.float32)
    if tur == "ahsap":
        taban = np.array([rng.uniform(25, 60), rng.uniform(50, 95), rng.uniform(85, 140)], np.float32)
        damar = rng.standard_normal((h // 4 + 2, w // 4 + 2)).astype(np.float32)
        damar = cv2.GaussianBlur(damar, (0, 0), sigmaX=14, sigmaY=1.0)
        damar = cv2.resize(damar, (w, h))
        damar = (damar - damar.mean()) / (damar.std() + 1e-6)
        if rng.random() < 0.5:
            damar = damar.T.copy() if h == w else damar
        img = taban * (1 + 0.16 * damar[..., None] + 0.12 * isik)
    elif tur == "gri":
        img = rng.uniform(70, 165) * (1 + 0.05 * isik) * np.ones((h, w, 3), np.float32)
    elif tur == "beyaz":
        img = rng.uniform(215, 245) * (1 + 0.03 * isik) * np.ones((h, w, 3), np.float32)
    elif tur == "koyu":
        img = rng.uniform(18, 55) * (1 + 0.10 * isik) * np.ones((h, w, 3), np.float32)
    else:  # kumas
        renk = rng.uniform(60, 200, size=3).astype(np.float32)
        img = renk * (1 + 0.08 * isik) * np.ones((h, w, 3), np.float32)
    img = img + 3.0 * ince
    return np.clip(img, 0, 255).astype(np.uint8)


def kirisik_uygula(fis, siddet, rng):
    """Wrinkles on the receipt: local warping (displacement) + dark shadow along ridge lines."""
    h, w = fis.shape[:2]
    kayma, golge = {"hafif": (1.5, 0.10), "agir": (7.0, 0.38)}[siddet]
    n1, n2 = _gurultu(h, w, 90, rng), _gurultu(h, w, 35, rng)
    sirt = np.exp(-np.abs(0.8 * n1 + 0.5 * n2) * 9.0)           # thin wrinkle lines ~1
    dx = kayma * _gurultu(h, w, 45, rng)
    dy = kayma * _gurultu(h, w, 45, rng)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(fis, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    egim = cv2.Sobel(cv2.GaussianBlur(n1, (0, 0), 10), cv2.CV_32F, 1, 0, ksize=3)
    egim = egim / (np.abs(egim).max() + 1e-6)
    karanlik = 0.8 * sirt + 0.7 * np.clip(-egim, 0, 1)        # only darkens
    carpan = np.clip(1 - golge * karanlik, 0.4, 1.0)
    return np.clip(out.astype(np.float32) * carpan[..., None], 0, 255).astype(np.uint8)


EGIKLIK = {  # top-edge scale (1 = none), rotation limit (degrees)
    None: (1.0, 6.0),
    "hafif": (0.86, 8.0),
    "agir": (0.28, 30.0),
}


def sahne_olustur(fis, bg, rng, egik=None, kirisik=None):
    """Places the receipt on the background. Returns (photo, receipt_box_xywh).

    bg: background (BGR). egik/kirisik: None, "hafif" or "agir".
    """
    if kirisik:
        fis = kirisik_uygula(fis, kirisik, rng)
    H, W = bg.shape[:2]
    h, w = fis.shape[:2]
    s, aci_sinir = EGIKLIK[egik]
    if egik is None:
        s = rng.uniform(0.94, 1.0)
    aci = np.deg2rad(rng.uniform(-aci_sinir, aci_sinir))
    hh = h * (0.40 + 0.60 * s) if egik else h
    cx = W / 2 + rng.uniform(-0.04, 0.04) * W
    cy = H / 2 + rng.uniform(-0.03, 0.03) * H
    yarim = np.array([[-w * s / 2, -hh / 2], [w * s / 2, -hh / 2],
                      [w / 2, hh / 2], [-w / 2, hh / 2]], np.float32)
    R = np.array([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]], np.float32)
    dst = (yarim @ R.T + np.array([cx, cy], np.float32)).astype(np.float32)
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    warp = cv2.warpPerspective(fis, M, (W, H), flags=cv2.INTER_LINEAR)
    maske = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
    maske_f = cv2.GaussianBlur(maske, (0, 0), 1.2).astype(np.float32)[..., None] / 255.0
    golge = cv2.GaussianBlur(np.roll(maske, (14, 10), axis=(0, 1)), (0, 0), 14).astype(np.float32)[..., None] / 255.0
    zemin = bg.astype(np.float32) * (1 - 0.40 * golge)
    foto = zemin * (1 - maske_f) + warp.astype(np.float32) * maske_f
    foto = np.clip(foto, 0, 255).astype(np.uint8)
    x, y, bw, bh = cv2.boundingRect(dst.astype(np.int32))
    return foto, (x, y, bw, bh)


PARLAMA = {"hafif": (0.08, 0.55), "agir": (0.12, 3.0)}   # sigma / receipt width, gain


def parlama_gercekci(foto, siddet, kutu, rng):
    """Glare with a soft, saturated core (+ 35% chance of a window-frame shape)."""
    sigma_oran, kazanc = PARLAMA[siddet]
    x, y, bw, bh = kutu
    sigma = sigma_oran * bw
    cx = x + bw * rng.uniform(0.3, 0.7)
    cy = y + bh * rng.uniform(0.2, 0.8)
    H, W = foto.shape[:2]
    r = int(4 * sigma)
    x0, x1, y0, y1 = max(int(cx - r), 0), min(int(cx + r), W), max(int(cy - r), 0), min(int(cy + r), H)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = np.exp(-(((xx - cx) / (1.25 * sigma)) ** 2 + ((yy - cy) / sigma) ** 2) / 2)
    if rng.random() < 0.35:                       # window frame: 4 panes
        pencere = np.ones_like(g)
        cizgi = max(int(0.012 * bw), 3)
        pencere[:, int(cx - x0) - cizgi:int(cx - x0) + cizgi] = 0.15
        pencere[int(cy - y0) - cizgi:int(cy - y0) + cizgi, :] = 0.15
        g = g * cv2.GaussianBlur(pencere, (0, 0), cizgi / 2)
    m = np.clip(g * kazanc, 0, 1)[..., None]
    roi = foto[y0:y1, x0:x1].astype(np.float32)
    foto = foto.copy()
    foto[y0:y1, x0:x1] = np.clip(roi * (1 - m) + 255.0 * m, 0, 255).astype(np.uint8)
    return foto
