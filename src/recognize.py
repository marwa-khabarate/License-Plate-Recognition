"""Détecte et lit la plaque principale d'une image."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.detect_plate import DEFAULT_WEIGHTS, detect_plates, load_detector
from src.features import extract_features
from src.paths import MODELS_DIR
from src.onnx_plate_reader import OnnxPlateReader
from src.plate_reader import PlateReader
from src.preprocessing import load_image
from src.segment_chars import segment_plate


@dataclass
class RecognitionResult:
    text: str
    plate_box: tuple[int, int, int, int] | None
    plate_confidence: float
    char_boxes: list[tuple[int, int, int, int]]


def load_models(
    detector_weights: Path, classifier_path: Path, onnx_ocr: bool = False, refine_ocr: bool = False, line_ocr: bool = False,
):
    if onnx_ocr:
        return load_detector(detector_weights), OnnxPlateReader(refine=refine_ocr, line_ocr=line_ocr)
    if not classifier_path.is_file():
        raise FileNotFoundError(f"{classifier_path} introuvable. Lancez python -m src.train_classifier.")
    return load_detector(detector_weights), joblib.load(classifier_path)


def recognize_plate(image: np.ndarray, detector, classifier, feature_kind: str = "hog") -> RecognitionResult:
    if isinstance(classifier, OnnxPlateReader):
        text, box, confidence = classifier.recognize(image, detector)
        return RecognitionResult(text, box, confidence, [])
    detections = detect_plates(detector, image)
    if not detections:
        return RecognitionResult("", None, 0.0, [])
    plate = max(detections, key=lambda detection: detection.confidence)
    if isinstance(classifier, PlateReader):
        text, segmentation = classifier.read(plate.crop)
        if segmentation is None:
            return RecognitionResult("", plate.box, plate.confidence, [])
    else:
        segmentation = segment_plate(plate.crop)
        text = ""
        if segmentation.chars:
            text = "".join(classifier.predict(extract_features(segmentation.chars, feature_kind)))

    x0, y0, x1, y1 = plate.box
    height, width = segmentation.resized.shape[:2]
    scale_x = (x1 - x0) / width
    scale_y = (y1 - y0) / height
    char_boxes = [
        (x0 + round(x * scale_x), y0 + round(y * scale_y),
         x0 + round((x + w) * scale_x), y0 + round((y + h) * scale_y))
        for x, y, w, h in segmentation.boxes
    ]
    return RecognitionResult(text, plate.box, plate.confidence, char_boxes)


def draw_result(image: np.ndarray, result: RecognitionResult) -> np.ndarray:
    annotated = image.copy()
    if result.plate_box is None:
        return annotated
    x0, y0, x1, y1 = result.plate_box
    color = (40, 210, 40)
    cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 2)
    caption = result.text or "Plaque detectee"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    (text_width, _), _ = cv2.getTextSize(caption, font, scale, 4)
    text_x = min(x0, max(0, annotated.shape[1] - text_width - 2))
    origin = (text_x, max(18, y0 - 6))
    cv2.putText(annotated, caption, origin, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(annotated, caption, origin, font, scale, color, 2, cv2.LINE_AA)
    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--clf", choices=["svm", "knn"], default="svm")
    parser.add_argument("--features", choices=["hog", "raw"], default="hog")
    parser.add_argument("--classifier", type=Path, help="Chemin explicite du modèle de caractères.")
    parser.add_argument("--onnx-ocr", action="store_true", help="Utilise les lecteurs préentraînés FastPlateOCR.")
    parser.add_argument("--refine-ocr", action="store_true", help="Examine plusieurs recadrages quand la lecture est incertaine.")
    parser.add_argument("--out", type=Path, help="Image annotée à enregistrer.")
    parser.add_argument("--line-ocr", action="store_true", help="Vérifie la lecture avec un second moteur ONNX.")
    args = parser.parse_args()
    if args.line_ocr and not (args.onnx_ocr and args.refine_ocr):
        parser.error("--line-ocr exige --onnx-ocr et --refine-ocr.")

    image = load_image(args.image)
    classifier_path = args.classifier or MODELS_DIR / f"{args.clf}_{args.features}.joblib"
    if args.refine_ocr and not args.onnx_ocr:
        parser.error("--refine-ocr exige --onnx-ocr.")
    if args.onnx_ocr and args.classifier:
        parser.error("--classifier et --onnx-ocr sont exclusifs.")
    default_weights = MODELS_DIR / "yolov8n_plate_grouped.pt" if args.onnx_ocr else DEFAULT_WEIGHTS
    detector, classifier = load_models(args.weights or default_weights, classifier_path, args.onnx_ocr, args.refine_ocr, args.line_ocr)
    result = recognize_plate(image, detector, classifier, args.features)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.out), draw_result(image, result)):
            raise OSError(f"Impossible d'enregistrer {args.out}")
    print(json.dumps(asdict(result)))


if __name__ == "__main__":
    main()
