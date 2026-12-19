"""Simple desktop GUI: load photos and show the quality-control decision.

Run (from the project root): python -m src.arayuz
Pick a photo -> (optionally) the document is auto-cropped -> the three methods' decisions are shown.
Models are loaded from results/ (produced by 05_model.ipynb).
"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

from src.features import OZELLIK_ADLARI, goruntu_oku, ozellikleri_hesapla
from src.kirp import fis_kutusu
from src.rules import KuralTabanli

KOK = Path(__file__).resolve().parent.parent
YONTEMLER = ("Rule-based", "Logistic Regression", "Random Forest")


class Motor:
    """Analysis logic independent of the GUI (testable)."""

    def __init__(self):
        self.modeller = {}
        for surum, ek in (("v1", ""), ("v2", "_v2")):
            self.modeller[surum] = (
                KuralTabanli.yukle(KOK / f"results/kural{ek}.json"),
                joblib.load(KOK / f"results/model_lr{ek}.joblib"),
                joblib.load(KOK / f"results/model_rf{ek}.joblib"))

    def analiz(self, yol, otomatik_kirp=True, surum="v1"):
        self.kural, self.lr, self.rf = self.modeller[surum]
        img = goruntu_oku(yol)
        kutu, oran = fis_kutusu(img) if otomatik_kirp else (None, 0.0)
        kullan = img
        if kutu is not None and 0.08 <= oran <= 0.95:
            x, y, w, h = kutu
            kullan = img[y:y + h, x:x + w]
        else:
            kutu = None
        X = pd.DataFrame([ozellikleri_hesapla(kullan)])[OZELLIK_ADLARI]
        karar, nedenler = self.kural.gerekce(X.iloc[0])
        sonuc = {
            "Rule-based": (karar == "yeniden_cek", None, nedenler),
            "Logistic Regression": (bool(self.lr.predict(X)[0]),
                                    float(self.lr.predict_proba(X)[0, 1]), []),
            "Random Forest": (bool(self.rf.predict(X)[0]),
                              float(self.rf.predict_proba(X)[0, 1]), []),
        }
        return {"goruntu": img, "kutu": kutu, "sonuc": sonuc,
                "ozellikler": X.iloc[0]}


class Uygulama(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Document Quality Control")
        self.geometry("1150x760")
        self.motor = Motor()
        self.dosyalar, self.sonuclar = [], {}
        self.foto = None

        ust = ttk.Frame(self, padding=8)
        ust.pack(fill="x")
        ttk.Button(ust, text="Select photo…", command=self.sec).pack(side="left")
        self.kirp = tk.BooleanVar(value=True)
        ttk.Checkbutton(ust, text="Auto-crop document (discard background)",
                        variable=self.kirp, command=self.yenile).pack(side="left", padx=12)
        ttk.Label(ust, text="Model version:").pack(side="left", padx=(12, 4))
        self.surum = tk.StringVar(value="v1")
        kutu = ttk.Combobox(ust, textvariable=self.surum, values=("v1", "v2"),
                            width=4, state="readonly")
        kutu.pack(side="left")
        kutu.bind("<<ComboboxSelected>>", lambda e: self.yenile())
        ttk.Label(ust, text="v1: simple degradations | v2: realistic scene (cropping must be on)",
                  foreground="#555").pack(side="left", padx=8)

        orta = ttk.Frame(self, padding=(8, 0))
        orta.pack(fill="both", expand=True)
        self.liste = tk.Listbox(orta, width=28, exportselection=False)
        self.liste.pack(side="left", fill="y")
        self.liste.bind("<<ListboxSelect>>", lambda e: self.goster())
        self.tuval = tk.Label(orta, bg="#222")
        self.tuval.pack(side="left", fill="both", expand=True, padx=8)

        sag = ttk.Frame(orta, width=330)
        sag.pack(side="left", fill="y")
        sag.pack_propagate(False)
        self.kartlar = {}
        for y in YONTEMLER:
            k = tk.Label(sag, text=y, anchor="w", justify="left", font=("Segoe UI", 11),
                         bg="#ddd", padx=10, pady=8, wraplength=300)
            k.pack(fill="x", pady=4)
            self.kartlar[y] = k
        self.ozet = tk.Label(sag, text="", anchor="nw", justify="left",
                             font=("Consolas", 9), wraplength=310)
        self.ozet.pack(fill="x", pady=8)
        self.durum = tk.Label(self, text="Select a photo to start.", anchor="w")
        self.durum.pack(fill="x", padx=8, pady=4)

    def sec(self):
        yollar = filedialog.askopenfilenames(
            title="Select receipt photo",
            filetypes=[("Image", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")])
        if not yollar:
            return
        self.dosyalar = list(yollar)
        self.sonuclar = {}
        self.liste.delete(0, "end")
        for y in self.dosyalar:
            self.liste.insert("end", Path(y).name)
        self.liste.selection_set(0)
        self.goster()

    def yenile(self):
        self.sonuclar = {}
        if self.dosyalar:
            self.goster()

    def goster(self):
        sec = self.liste.curselection()
        if not sec:
            return
        yol = self.dosyalar[sec[0]]
        self.durum.config(text=f"Analysing: {Path(yol).name} …")
        self.update_idletasks()
        try:
            if yol not in self.sonuclar:
                self.sonuclar[yol] = self.motor.analiz(yol, self.kirp.get(), self.surum.get())
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Error", f"{Path(yol).name}\n{e}")
            self.durum.config(text="Error.")
            return
        s = self.sonuclar[yol]
        uyari = ("  |  WARNING: v2 was trained on cropped images, unreliable with cropping off"
                 if self.surum.get() == "v2" and not self.kirp.get() else "")

        gor = cv2.cvtColor(s["goruntu"], cv2.COLOR_BGR2RGB)
        if s["kutu"] is not None:
            x, y, w, h = s["kutu"]
            cv2.rectangle(gor, (x, y), (x + w, y + h), (0, 200, 0),
                          max(3, gor.shape[1] // 250))
        im = Image.fromarray(gor)
        im.thumbnail((620, 640))
        self.foto = ImageTk.PhotoImage(im)
        self.tuval.config(image=self.foto)

        for ad in YONTEMLER:
            cek, p, nedenler = s["sonuc"][ad]
            metin = f"{ad}\n{'RETAKE' if cek else 'ACCEPT'}"
            if p is not None:
                metin += f"   (retake probability {p:.2f})"
            if nedenler:
                metin += "\n" + "\n".join(nedenler)
            self.kartlar[ad].config(text=metin, bg="#f5b7b1" if cek else "#abebc6")
        o = s["ozellikler"]
        self.ozet.config(text="Features:\n" + "\n".join(
            f"{k:20}{v:10.3f}" for k, v in o.items()))
        self.durum.config(text=(f"{Path(yol).name}  |  green frame: detected document"
                                if s["kutu"] is not None else Path(yol).name) + uyari)


def main():
    Uygulama().mainloop()


if __name__ == "__main__":
    main()
