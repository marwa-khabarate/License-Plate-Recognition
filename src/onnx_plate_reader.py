"""Lecture de plaques sur CPU avec les modèles FastPlateOCR CCT v2."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

import cv2
import numpy as np

from src.detect_plate import detect_plates, expand_box

ASSET_URL = "https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/"
MODELS = (
    ("cct-s-v2-global-model", "cct_s_v2_global.onnx",
     "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b"),
    ("cct-xs-v2-global-model", "cct_xs_v2_global.onnx",
     "8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44"),
)
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
REFINEMENT_THRESHOLD = -0.08


@dataclass(frozen=True)
class Reading:
    text: str
    log_confidence: float
    box: tuple[int, int, int, int]
    detection_confidence: float


def verified_asset(path: Path, url: str, digest: str) -> Path:
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path

    with tempfile.TemporaryDirectory(dir=directory) as temp:
        downloaded = Path(temp) / path.name
        with urllib.request.urlopen(url, timeout=90) as response, downloaded.open("wb") as output:
            shutil.copyfileobj(response, output)
        if hashlib.sha256(downloaded.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Empreinte du modèle OCR inattendue : {path.name}")
        downloaded.replace(path)
    return path


class OnnxPlateReader:
    def __init__(self, refine: bool = False, line_ocr: bool = False) -> None:
        self.refine = refine
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Installez onnxruntime pour utiliser --onnx-ocr.") from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.sessions = [
            ort.InferenceSession(
                str(verified_asset(Path.home() / ".cache" / "fast-plate-ocr" / model / filename,
                                   ASSET_URL + filename, digest)),
                sess_options=options, providers=["CPUExecutionProvider"],
            )
            for model, filename, digest in MODELS
        ]
        self.line_reader = None
        if line_ocr:
            from src.line_ocr import LineOcr

            self.line_reader = LineOcr()

    def _scores(self, crops: list[np.ndarray]) -> list[list[tuple[str, float]]]:
        batch = np.stack([cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (128, 64)) for crop in crops])
        readings: list[list[tuple[str, float]]] = [[] for _ in crops]
        for session in self.sessions:
            for result, probabilities in zip(readings, session.run(["plate"], {"input": batch})[0], strict=True):
                raw = "".join(ALPHABET[i] for i in probabilities.argmax(axis=1)).rstrip("_")
                text = raw.replace("_", "")
                if len(text) >= 2:
                    score = float(np.log(np.clip(probabilities.max(axis=1)[:len(raw)], 1e-6, 1)).mean())
                    result.append((text, score))
        return readings

    def read(self, crop: np.ndarray) -> str:
        readings = self._scores([crop])[0]
        return max(readings, key=lambda item: item[1])[0] if readings else ""

    def _refine_reading(self, image: np.ndarray, detector, raw_box, detection_confidence: float) -> Reading | None:
        height, width = image.shape[:2]
        raw_boxes = [(raw_box, detection_confidence)]
        x0, y0, x1, y1 = expand_box(raw_box, 2.2, width, height)
        for detection in detect_plates(detector, image[y0:y1, x0:x1], conf=0.08)[:2]:
            a, b, c, d = detection.raw_box
            raw_boxes.append(((a + x0, b + y0, c + x0, d + y0), detection.confidence))

        crops, metadata = [], []
        for raw, confidence in raw_boxes:
            for margin in (0.08, 0.18, 0.34):
                box = expand_box(raw, margin, width, height)
                a, b, c, d = box
                if c - a >= 2 and d - b >= 2:
                    crops.append(image[b:d, a:c])
                    metadata.append((box, confidence))
        if not crops:
            return None
        readings = [
            Reading(text, score, box, confidence)
            for candidates, (box, confidence) in zip(self._scores(crops), metadata, strict=True)
            for text, score in candidates
        ]
        return max(
            readings,
            key=lambda reading: reading.log_confidence + 0.10 * np.log(reading.detection_confidence),
            default=None,
        )

    def recognize(self, image: np.ndarray, detector) -> tuple[str, tuple[int, int, int, int] | None, float]:
        detections = detect_plates(detector, image) or detect_plates(detector, image, conf=0.07)
        height, width = image.shape[:2]
        if detections:
            raw_box, confidence = detections[0].raw_box, detections[0].confidence
        else:
            flipped = detect_plates(detector, cv2.flip(image, 1), conf=0.07)
            if not flipped:
                return "", None, 0.0
            x0, y0, x1, y1 = flipped[0].raw_box
            raw_box, confidence = (width - x1, y0, width - x0, y1), flipped[0].confidence

        box = expand_box(raw_box, 0.18, width, height)
        x0, y0, x1, y1 = box
        if x1 - x0 < 2 or y1 - y0 < 2:
            return "", None, 0.0
        initial = self._scores([image[y0:y1, x0:x1]])[0]
        text, score = max(initial, key=lambda item: item[1], default=("", -np.inf))
        if self.refine and score < REFINEMENT_THRESHOLD:
            reading = self._refine_reading(image, detector, raw_box, confidence)
            if reading is not None:
                text, box, confidence = reading.text, reading.box, reading.detection_confidence
                score = reading.log_confidence
        if self.line_reader is not None:
            text = self.line_reader.confirm(image, box, text, score)
        return text, box, confidence
