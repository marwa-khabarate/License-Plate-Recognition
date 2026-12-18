"""Interface de bureau pour le sujet 6 - reconnaissance de plaques."""

from __future__ import annotations

import argparse
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from src.paths import MODELS_DIR, RAW_IMAGES_DIR

BACKGROUND = "#F5F7FA"
SURFACE = "#FFFFFF"
INK = "#182C3D"
MUTED = "#607589"
ACCENT = "#087C75"
BORDER = "#DDE5EC"
METHODS = ("OCR amélioré", "SVM + HOG (sujet 6)")


class PlateApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("License Plate Recognition | Sujet 6")
        width = min(1060, root.winfo_screenwidth() - 60)
        height = min(700, root.winfo_screenheight() - 90)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(760, 550)
        self.root.configure(bg=BACKGROUND)

        self.image: Image.Image | None = None
        self.annotated: Image.Image | None = None
        self.filename: Path | None = None
        self.models = {}
        self.events: Queue = Queue()
        self.busy = False

        self.method = tk.StringVar(value=METHODS[0])
        self.status = tk.StringVar(value="Sélectionnez une image de véhicule.")
        self.file_label = tk.StringVar(value="Aucune image sélectionnée")

        self._build()
        self.root.after(80, self._poll)

    def _build(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=7)
        style.configure("Action.TButton", background=ACCENT, foreground="white", font=("Segoe UI", 11, "bold"),
                        padding=(16, 10), borderwidth=0)
        style.map("Action.TButton", background=[("disabled", "#A1B6B6"), ("active", "#06665F")])
        style.configure("Secondary.TButton", background=SURFACE, foreground=INK, padding=(14, 9),
                        font=("Segoe UI", 10), borderwidth=1, relief="flat")

        header = tk.Frame(self.root, bg=SURFACE, padx=26, pady=20)
        header.pack(fill="x")
        tk.Label(header, text="Reconnaissance de plaques", font=("Segoe UI", 23, "bold"),
                 bg=SURFACE, fg=INK).pack(anchor="w")
        tk.Label(header, text="Sujet 6  ·  Vision par ordinateur  ·  CPU",
                 font=("Segoe UI", 10), bg=SURFACE, fg=MUTED).pack(anchor="w", pady=(4, 0))

        body = tk.Frame(self.root, bg=BACKGROUND, padx=24, pady=18)
        body.pack(fill="both", expand=True)

        controls = tk.Frame(body, bg=BACKGROUND)
        controls.pack(fill="x", pady=(0, 12))
        self.open_button = ttk.Button(controls, text="Choisir une image", style="Secondary.TButton", command=self.choose)
        self.open_button.pack(side="left")
        tk.Label(controls, textvariable=self.file_label, bg=BACKGROUND, fg=MUTED,
                 font=("Segoe UI", 10), anchor="w", width=1).pack(side="left", padx=10, fill="x", expand=True)

        self.method_box = ttk.Combobox(controls, textvariable=self.method, values=METHODS,
                                      state="readonly", width=24, font=("Segoe UI", 10))
        self.method_box.pack(side="right", padx=(8, 0))
        tk.Label(controls, text="Méthode", bg=BACKGROUND, fg=INK,
                 font=("Segoe UI", 10)).pack(side="right")

        previews = tk.Frame(body, bg=BACKGROUND)
        previews.pack(fill="both", expand=True)
        previews.columnconfigure((0, 1), weight=1, uniform="preview")
        previews.rowconfigure(0, weight=1)
        self.original_view = self._preview(previews, "Image originale", 0)
        self.annotated_view = self._preview(previews, "Résultat de la détection", 1)

        result = tk.Frame(body, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1, padx=18, pady=12)
        result.pack(fill="x", pady=(14, 0))
        result.columnconfigure(0, weight=1)
        tk.Label(result, text="Plaque reconnue", bg=SURFACE, fg=MUTED,
                 font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.plate_label = tk.Label(result, text="—", bg=SURFACE, fg=ACCENT, font=("Consolas", 29, "bold"))
        self.plate_label.grid(row=1, column=0, sticky="w")
        self.confidence_label = tk.Label(result, text="", bg=SURFACE, fg=MUTED, font=("Segoe UI", 10))
        self.confidence_label.grid(row=2, column=0, sticky="w")

        self.save_button = ttk.Button(result, text="Enregistrer l'image", style="Secondary.TButton",
                                      command=self.save, state="disabled")
        self.save_button.grid(row=1, column=1, padx=(10, 12))
        self.run_button = ttk.Button(result, text="Analyser la plaque", style="Action.TButton",
                                     command=self.analyze, state="disabled")
        self.run_button.grid(row=1, column=2)

        footer = tk.Frame(body, bg=BACKGROUND)
        footer.pack(fill="x", pady=(9, 0))
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=110)
        self.progress.pack(side="right")
        tk.Label(footer, textvariable=self.status, bg=BACKGROUND, fg=MUTED,
                 font=("Segoe UI", 10), anchor="w").pack(side="left", fill="x", expand=True)

    def _preview(self, parent: tk.Frame, title: str, column: int) -> tk.Label:
        card = tk.Frame(parent, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1)
        card.grid(row=0, column=column, padx=(0, 6) if column == 0 else (6, 0), sticky="nsew")
        tk.Label(card, text=title, bg=SURFACE, fg=INK, font=("Segoe UI", 11, "bold"),
                 padx=15, pady=12).pack(anchor="w")
        view = tk.Label(card, bg="#EEF2F6", fg=MUTED, text="Aperçu de l'image",
                        font=("Segoe UI", 11), anchor="center")
        view.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        view.bind("<Configure>", self._resize_previews)
        return view

    def _resize_previews(self, event=None) -> None:
        if hasattr(self, "original_view") and hasattr(self, "annotated_view"):
            self._display(self.original_view, self.image, "Aperçu de l'image")
            self._display(self.annotated_view, self.annotated, "Le résultat apparaîtra ici")

    @staticmethod
    def _display(view: tk.Label, image: Image.Image | None, placeholder: str) -> None:
        if image is None:
            view.configure(image="", text=placeholder)
            view.image = None
            return
        bounds = (max(1, view.winfo_width() - 12), max(1, view.winfo_height() - 12))
        preview = ImageOps.contain(image, bounds, method=Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(preview)
        view.configure(image=photo, text="")
        view.image = photo

    def choose(self) -> None:
        path = filedialog.askopenfilename(
            title="Choisir une image de véhicule",
            initialdir=RAW_IMAGES_DIR if RAW_IMAGES_DIR.exists() else Path.home(),
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Tous les fichiers", "*.*")]
        )
        if path:
            self.open_image(Path(path))

    def open_image(self, path: Path) -> None:
        if self.busy:
            return
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Image illisible", str(exc))
            return
        self.image = image
        self.filename = path
        self.annotated = None
        self.file_label.set(path.name)
        self.plate_label.configure(text="—")
        self.confidence_label.configure(text="")
        self.save_button.configure(state="disabled")
        self.run_button.configure(state="normal")
        self.status.set("Image chargée. Cliquez sur « Analyser la plaque ».")
        self._resize_previews()

    def analyze(self) -> None:
        if self.busy or self.image is None:
            return
        self.busy = True
        self.open_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.save_button.configure(state="disabled")
        self.method_box.configure(state="disabled")
        self.annotated = None
        self.plate_label.configure(text="—")
        self.confidence_label.configure(text="")
        self._resize_previews()
        self.status.set("Chargement du modèle et reconnaissance en cours…")
        self.progress.start(12)
        Thread(target=self._recognize, args=(self.image.copy(), self.method.get()), daemon=True).start()

    def _recognize(self, image: Image.Image, method: str) -> None:
        try:
            import cv2
            import numpy as np
            from src.recognize import draw_result, load_models, recognize_plate

            if method not in self.models:
                enhanced = method == METHODS[0]
                self.models[method] = load_models(
                    MODELS_DIR / "yolov8n_plate_grouped.pt",
                    MODELS_DIR / "svm_hog_grouped.joblib",
                    onnx_ocr=enhanced, refine_ocr=enhanced, line_ocr=enhanced,
                )
            detector, classifier = self.models[method]
            pixels = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            result = recognize_plate(pixels, detector, classifier)
            annotated = Image.fromarray(cv2.cvtColor(draw_result(pixels, result), cv2.COLOR_BGR2RGB))
            self.events.put(("result", result, annotated))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _poll(self) -> None:
        try:
            event = self.events.get_nowait()
        except Empty:
            self.root.after(80, self._poll)
            return
        self.busy = False
        self.progress.stop()
        self.open_button.configure(state="normal")
        self.run_button.configure(state="normal")
        self.method_box.configure(state="readonly")
        if event[0] == "error":
            self.status.set("Échec de l'analyse.")
            messagebox.showerror("Reconnaissance impossible", event[1])
        else:
            _, result, self.annotated = event
            if result.plate_box is None:
                self.plate_label.configure(text="Aucune plaque détectée")
                self.confidence_label.configure(text="")
                self.status.set("Analyse terminée.")
            else:
                self.plate_label.configure(text=result.text or "Plaque non lisible")
                self.confidence_label.configure(text=f"Confiance de localisation : {result.plate_confidence:.1%}")
                self.status.set("Reconnaissance terminée." if result.text else "Plaque localisée, lecture incertaine.")
            self.save_button.configure(state="normal")
            self._resize_previews()
        self.root.after(80, self._poll)

    def save(self) -> None:
        if self.annotated is None or self.filename is None:
            return
        path = filedialog.asksaveasfilename(
            title="Enregistrer le résultat", initialfile=f"{self.filename.stem}_reconnu.png",
            defaultextension=".png", filetypes=[("Image PNG", "*.png"), ("Image JPEG", "*.jpg")],
        )
        if path:
            try:
                self.annotated.save(path)
                self.status.set(f"Image enregistrée : {Path(path).name}")
            except OSError as exc:
                messagebox.showerror("Enregistrement impossible", str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Image à afficher au démarrage.")
    args = parser.parse_args()
    root = tk.Tk()
    app = PlateApp(root)
    if args.image:
        root.after(150, lambda: app.open_image(args.image))
    root.mainloop()


if __name__ == "__main__":
    main()
