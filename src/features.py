"""Image quality measures: sharpness (netlik), brightness (parlaklik), contrast (kontrast)."""
import cv2
import numpy as np

HEDEF_GENISLIK = 1000  # Resized to this width before every measurement.
KIRPIK_GENISLIK = 600  # The cropped receipt is resized to this width.
KENAR_PAYI = 0.02      # Ignore line/band artefacts at the borders.


def icerik_kutusu(gri):
    """Returns the (x, y, w, h) box of the text-bearing region of the receipt.

    Finds dark pixels (ink), merges them and takes the largest region.
    Returns the whole image if nothing is found.
    """
    h, w = gri.shape
    mx, my = int(w * KENAR_PAYI), int(h * KENAR_PAYI)
    kenarsiz = np.full_like(gri, 255)
    kenarsiz[my:h - my, mx:w - mx] = gri[my:h - my, mx:w - mx]

    bulanik = cv2.GaussianBlur(kenarsiz, (5, 5), 0)
    _, maske = cv2.threshold(bulanik, 0, 255,
                             cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    maske = cv2.dilate(maske, cv2.getStructuringElement(cv2.MORPH_RECT, (51, 51)))

    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return 0, 0, w, h
    # Also include meaningful regions next to the largest one
    # (header/logo parts can look detached from the receipt).
    en_buyuk = max(cv2.contourArea(c) for c in konturlar)
    parcalar = [c for c in konturlar if cv2.contourArea(c) >= 0.05 * en_buyuk]
    return cv2.boundingRect(np.vstack(parcalar))


def ara_ton_orani(yol):
    """Share of gray mid-tones among ink pixels (0-1).

    ~0 for scans thresholded to pure black and white (binarized); for those,
    Laplacian sharpness is falsely high because of hard edges.
    Computed at the original resolution (resizing creates mid-tones).
    """
    g = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError(f"Could not read image: {yol}")
    murekkep = g < 200
    if not murekkep.any():
        return 0.0
    return float(((g >= 60) & (g < 200)).sum() / murekkep.sum())


def goruntu_oku(yol):
    """Reads a BGR image. Also works with non-ASCII paths (cv2.imread does not)."""
    try:
        img = cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        img = None
    if img is None:
        raise ValueError(f"Could not read image: {yol}")
    return img


def _gri_hazirla(yol, hedef_genislik, kirp):
    """Takes a path or BGR array; resizes to a fixed width, (optionally) crops, returns grayscale."""
    img = yol if isinstance(yol, np.ndarray) else goruntu_oku(yol)

    oran = hedef_genislik / img.shape[1]
    img = cv2.resize(img, None, fx=oran, fy=oran)
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if kirp:
        x, y, w, h = icerik_kutusu(gri)
        gri = gri[y:y + h, x:x + w]
        # Resize the receipt itself to a fixed width: the score should depend
        # on text sharpness relative to the receipt, not its size on the canvas.
        k = KIRPIK_GENISLIK / gri.shape[1]
        gri = cv2.resize(gri, None, fx=k, fy=k)
    return gri


def olcutleri_hesapla(yol, hedef_genislik=HEDEF_GENISLIK, kirp=True):
    """Returns (netlik, parlaklik, kontrast) from a file path.

    The image is first resized to a fixed width (aspect ratio kept), since
    sharpness depends on resolution. With kirp=True the measurement is made only
    on the text region of the receipt; empty background does not distort the score.
    Raises ValueError on unreadable files.
    """
    gri = _gri_hazirla(yol, hedef_genislik, kirp)
    netlik = cv2.Laplacian(gri, cv2.CV_64F).var()
    parlaklik = gri.mean()
    kontrast = gri.std()
    return float(netlik), float(parlaklik), float(kontrast)


OZELLIK_ADLARI = ["netlik", "parlaklik", "kontrast",
                  "asiri_parlak", "asiri_karanlik", "kenar_yogunlugu",
                  # 3 extra features beyond the original plan: glare is a local
                  # degradation and global averages dilute it.
                  "parlak_blok_max", "murekkep_min_oran", "murekkep_bos_hucre"]

KARANLIK_ESIGI = 80   # was 20; with severe darkening the background drops to ~45 and 20 missed it
PARLAK_ESIGI = 245
BLOK_BOYUTU = 40      # for parlak_blok_max (at 600 px cropped width)
MUREKKEP_ESIGI = 150  # pixels below this value count as "ink"
IZGARA = (8, 3)       # (rows, cols) cell count for ink density


def _blok_ortalamalari(gri, b):
    h, w = gri.shape
    h2, w2 = h // b * b, w // b * b
    t = gri[:h2, :w2].reshape(h2 // b, b, w2 // b, b).astype(np.float32)
    return t.mean(axis=(1, 3))


def _murekkep_hucreleri(gri):
    """Cell map (rows x cols) of the ink pixel ratio."""
    murekkep = (gri < MUREKKEP_ESIGI).astype(np.float32)
    gy, gx = IZGARA
    h, w = murekkep.shape
    hh, ww = h // gy * gy, w // gx * gx
    return murekkep[:hh, :ww].reshape(gy, hh // gy, gx, ww // gx).mean(axis=(1, 3))


def ozellikleri_hesapla(yol, hedef_genislik=HEDEF_GENISLIK, kirp=True):
    """Returns the features as a dict from a file path (OZELLIK_ADLARI).

    The first 6 are the planned features. The last 3 are meant to catch glare:
      parlak_blok_max    : mean of the brightest 40x40 block (local glare).
      murekkep_min_oran  : lowest-ink-density cell / mean cell.
      murekkep_bos_hucre : share of cells with less than 20% of the mean ink.
    Glare erases text locally; whole-image averages miss it,
    cell-based measures catch it.
    """
    gri = _gri_hazirla(yol, hedef_genislik, kirp)
    kenar = cv2.Canny(gri, 100, 200)
    hucre = _murekkep_hucreleri(gri)
    ort = hucre.mean() + 1e-6
    return {
        "netlik": float(cv2.Laplacian(gri, cv2.CV_64F).var()),
        "parlaklik": float(gri.mean()),
        "kontrast": float(gri.std()),
        "asiri_parlak": float((gri > PARLAK_ESIGI).mean()),
        "asiri_karanlik": float((gri < KARANLIK_ESIGI).mean()),
        "kenar_yogunlugu": float((kenar > 0).mean()),
        "parlak_blok_max": float(_blok_ortalamalari(gri, BLOK_BOYUTU).max()),
        "murekkep_min_oran": float(hucre.min() / ort),
        "murekkep_bos_hucre": float((hucre < 0.2 * ort).mean()),
    }
