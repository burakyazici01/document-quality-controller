"""Görüntü kalite ölçüleri: netlik, parlaklik, kontrast."""
import cv2
import numpy as np

HEDEF_GENISLIK = 1000  # Her ölçümden önce aynı genişliğe getirilir.
KIRPIK_GENISLIK = 600  # Kırpılan fiş bu genişliğe getirilir.
KENAR_PAYI = 0.02      # Kenardaki çizgi/bant artefaktlarını yok saymak için.


def icerik_kutusu(gri):
    """Fişin yazı içeren bölgesinin (x, y, w, h) kutusunu döndürür.

    Koyu pikselleri (mürekkep) bulur, birleştirir ve en büyük bölgeyi alır.
    Bulamazsa tüm görüntüyü döndürür.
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
    # Büyük bölgenin yanında kalan anlamlı bölgeleri de kutuya kat
    # (başlık/logo gibi parçalar fişten kopuk görünebilir).
    en_buyuk = max(cv2.contourArea(c) for c in konturlar)
    parcalar = [c for c in konturlar if cv2.contourArea(c) >= 0.05 * en_buyuk]
    return cv2.boundingRect(np.vstack(parcalar))


def ara_ton_orani(yol):
    """Mürekkep pikselleri arasında gri ara tonların payı (0-1).

    Siyah-beyaza eşiklenmiş (binarize) taramalarda ~0 çıkar; bunlarda
    Laplacian netliği kenar sertliğinden dolayı sahte yüksek olur.
    Orijinal çözünürlükte hesaplanır (yeniden boyutlama ara ton üretir).
    """
    g = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError(f"Görüntü okunamadı: {yol}")
    murekkep = g < 200
    if not murekkep.any():
        return 0.0
    return float(((g >= 60) & (g < 200)).sum() / murekkep.sum())


def goruntu_oku(yol):
    """BGR görüntü okur. Türkçe karakterli yollarda da çalışır (cv2.imread çalışmaz)."""
    try:
        img = cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        img = None
    if img is None:
        raise ValueError(f"Görüntü okunamadı: {yol}")
    return img


def _gri_hazirla(yol, hedef_genislik, kirp):
    """Yol veya BGR dizi alır; sabit genişliğe getirir, (isteğe bağlı) kırpar, gri döndürür."""
    img = yol if isinstance(yol, np.ndarray) else goruntu_oku(yol)

    oran = hedef_genislik / img.shape[1]
    img = cv2.resize(img, None, fx=oran, fy=oran)
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if kirp:
        x, y, w, h = icerik_kutusu(gri)
        gri = gri[y:y + h, x:x + w]
        # Fişin kendisini sabit genişliğe getir: skor fişin tuvaldeki
        # boyutuna değil, yazının fişe göre netliğine bağlı olsun.
        k = KIRPIK_GENISLIK / gri.shape[1]
        gri = cv2.resize(gri, None, fx=k, fy=k)
    return gri


def olcutleri_hesapla(yol, hedef_genislik=HEDEF_GENISLIK, kirp=True):
    """Dosya yolundan (netlik, parlaklik, kontrast) döndürür.

    Görüntü önce sabit genişliğe getirilir (en-boy oranı korunur), çünkü
    netlik çözünürlüğe bağlıdır. kirp=True ise ölçüm sadece fişin yazı
    bölgesinde yapılır; boş arka plan skoru bozmaz.
    Okunamayan dosyada ValueError atar.
    """
    gri = _gri_hazirla(yol, hedef_genislik, kirp)
    netlik = cv2.Laplacian(gri, cv2.CV_64F).var()
    parlaklik = gri.mean()
    kontrast = gri.std()
    return float(netlik), float(parlaklik), float(kontrast)


OZELLIK_ADLARI = ["netlik", "parlaklik", "kontrast",
                  "asiri_parlak", "asiri_karanlik", "kenar_yogunlugu",
                  # Plan dışı 3 ek özellik: parlama yerel bir bozulma, genel
                  # ortalamalar onu seyreltiyor (bkz. notlar.md, Hafta 2).
                  "parlak_blok_max", "murekkep_min_oran", "murekkep_bos_hucre"]

KARANLIK_ESIGI = 80   # 20 idi; karartma ağırda zemin ~45'e iniyor, 20'yi yakalamıyordu
PARLAK_ESIGI = 245
BLOK_BOYUTU = 40      # parlak_blok_max için (kırpık 600 px genişlikte)
MUREKKEP_ESIGI = 150  # bu değerin altındaki pikseller "mürekkep" sayılır
IZGARA = (8, 3)       # mürekkep yoğunluğu için (satır, sütun) hücre sayısı


def _blok_ortalamalari(gri, b):
    h, w = gri.shape
    h2, w2 = h // b * b, w // b * b
    t = gri[:h2, :w2].reshape(h2 // b, b, w2 // b, b).astype(np.float32)
    return t.mean(axis=(1, 3))


def _murekkep_hucreleri(gri):
    """Mürekkep piksel oranının (satır x sütun) hücre haritası."""
    murekkep = (gri < MUREKKEP_ESIGI).astype(np.float32)
    gy, gx = IZGARA
    h, w = murekkep.shape
    hh, ww = h // gy * gy, w // gx * gx
    return murekkep[:hh, :ww].reshape(gy, hh // gy, gx, ww // gx).mean(axis=(1, 3))


def ozellikleri_hesapla(yol, hedef_genislik=HEDEF_GENISLIK, kirp=True):
    """Dosya yolundan özellikleri sözlük olarak döndürür (OZELLIK_ADLARI).

    İlk 6 özellik planın özellikleridir. Son 3'ü parlamayı yakalamak için:
      parlak_blok_max    : en parlak 40x40 bloğun ortalaması (yerel parlama).
      murekkep_min_oran  : mürekkep yoğunluğu en düşük hücre / ortalama hücre.
      murekkep_bos_hucre : mürekkebi ortalamanın %20'sinden az hücrelerin oranı.
    Parlama yazıyı yerel olarak siler; tüm görüntünün ortalamaları bunu görmez,
    hücre bazlı ölçüler görür.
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
