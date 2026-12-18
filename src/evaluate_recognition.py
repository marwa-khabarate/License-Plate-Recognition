"""Entraîne et évalue la reconnaissance sur le découpage par groupes d'images."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import joblib

from src.convert_voc_to_yolo import parse_voc_xml
from src.detect_plate import DEFAULT_MARGIN, expand_box, load_dataset_meta
from src.paths import MODELS_DIR, OUTPUTS_DIR, RAW_ANNOTATIONS_DIR, RAW_IMAGES_DIR, ROOT
from src.plate_reader import fit_plate_reader
from src.preprocessing import load_image
from src.recognize import draw_result, load_models, recognize_plate
from src.segment_chars import BinarizeParams, load_reference, segment_characters
from src.train_classifier import fit_classifier

EXTRA_REFERENCE = ROOT / "annotations" / "plates_reference_additional.csv"
CLASSIFIER = MODELS_DIR / "svm_hog_grouped.joblib"
TUNED_CLASSIFIER = MODELS_DIR / "svm_hog_tuned.joblib"
DETECTOR = MODELS_DIR / "yolov8n_plate_grouped.pt"

TRAIN_BINARIZATIONS = (
    BinarizeParams(),
    BinarizeParams(method="otsu"),
    BinarizeParams(block_size=35, C=7),
)


def reference_splits() -> dict:
    """Une plaque lisible par groupe, avec un seul objet annoté sur l'image."""
    with EXTRA_REFERENCE.open(encoding="utf-8-sig", newline="") as handle:
        extra = list(csv.DictReader(handle))
    references = {row["image"]: row["text"] for row in extra}
    rejected_alignment = {row["image"] for row in extra if row.get("training_alignment") == "reject"}
    for row in load_reference():
        stem, index = Path(row["crop"]).stem.rsplit("_", 1)
        if index == "0":
            references.setdefault(stem, row["text"])

    metadata = load_dataset_meta()["images"]
    splits = {"train": {}, "val": {}, "test": {}}
    for stem, text in sorted(references.items()):
        entry = metadata[stem]
        objects = parse_voc_xml(RAW_ANNOTATIONS_DIR / f"{stem}.xml").objects
        if len(objects) != 1:
            continue
        if not re.fullmatch(r"[A-Z0-9]+", text):
            raise ValueError(f"Transcription invalide : {stem}")
        splits[entry["split"]].setdefault(entry["group"], (stem, entry["source_image"], text, objects[0].box))

    # Une même immatriculation peut apparaître dans deux photos différentes.
    held_out_texts = {item[2] for split in ("val", "test") for item in splits[split].values()}
    splits["train"] = {
        group: item for group, item in splits["train"].items() if item[2] not in held_out_texts and item[0] not in rejected_alignment
    }
    return {split: list(rows.values()) for split, rows in splits.items()}


def train(rows: list, classifier_path: Path, tuned: bool = False) -> dict:
    aligned = []
    fallback = 0
    for _, filename, text, box in rows:
        image = load_image(RAW_IMAGES_DIR / filename)
        height, width = image.shape[:2]
        x0, y0, x1, y1 = expand_box(box, DEFAULT_MARGIN, width, height)
        crop = image[y0:y1, x0:x1]
        for index, params in enumerate(TRAIN_BINARIZATIONS):
            chars = segment_characters(crop, bp=params)
            if len(chars) == len(text):
                aligned.append((text, chars))
                fallback += index > 0
                break
    if tuned:
        classifier, counts = fit_plate_reader(aligned)
    else:
        classifier, counts = fit_classifier(aligned, "svm", "hog")
    variant = "tuned" if tuned else "grouped"
    classifier_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, classifier_path)
    metrics = {"reference_plates": len(rows), "recovered_by_alternative_threshold": fallback, **counts}
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / f"recognition_{variant}_training.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )
    return metrics


def edit_distance(expected: str, predicted: str) -> int:
    """Compte le nombre minimal de suppressions, insertions et substitutions."""
    previous = list(range(len(predicted) + 1))
    for i, truth in enumerate(expected, 1):
        current = [i]
        for j, guess in enumerate(predicted, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (truth != guess)))
        previous = current
    return previous[-1]


def evaluate(
    rows: list, detector_path: Path, classifier_path: Path, split: str,
    tuned: bool = False, onnx_ocr: bool = False, refine_ocr: bool = False, line_ocr: bool = False,
) -> dict:
    if not rows:
        raise ValueError(f"Aucune plaque transcrite disponible sur le split {split}.")
    detector, classifier = load_models(detector_path, classifier_path, onnx_ocr, refine_ocr, line_ocr)
    mode = "onnx" if onnx_ocr else "tuned" if tuned else ""
    if refine_ocr:
        mode += "_refined"
    if line_ocr:
        mode += "_line"
    report_name = f"{split}_{mode}" if mode else split
    examples = {}
    findings = []
    for stem, filename, text, _ in rows:
        image = load_image(RAW_IMAGES_DIR / filename)
        result = recognize_plate(image, detector, classifier)
        success = result.text == text
        findings.append({
            "image": filename, "expected": text, "predicted": result.text,
            "detected": result.plate_box is not None, "exact_match": success,
        })
        examples.setdefault(success, (stem, image, result))

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for success, (stem, image, result) in examples.items():
        label = "success" if success else "error"
        path = OUTPUTS_DIR / f"recognition_{report_name}_{label}_{stem}.png"
        if not cv2.imwrite(str(path), draw_result(image, result)):
            raise OSError(f"Impossible d'enregistrer {path}")
    aligned = [r for r in findings if len(r["expected"]) == len(r["predicted"])]
    n_chars = sum(len(r["expected"]) for r in aligned)
    correct_chars = sum(sum(a == b for a, b in zip(r["expected"], r["predicted"])) for r in aligned)
    report = {
        "split": split, "images": len(findings),
        "images_with_detection": sum(r["detected"] for r in findings),
        "plate_exact_matches": sum(r["exact_match"] for r in findings),
        "plates_with_expected_length": len(aligned),
        "aligned_characters": n_chars,
        "character_accuracy_aligned": correct_chars / n_chars if n_chars else None,
        "character_error_rate": sum(edit_distance(r["expected"], r["predicted"]) for r in findings)
        / sum(len(r["expected"]) for r in findings),
        "plates": findings,
    }
    (OUTPUTS_DIR / f"recognition_{report_name}_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--weights", type=Path, default=DETECTOR)
    parser.add_argument("--classifier", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tuned", action="store_true", help="Utilise le SVM et la segmentation multivariantes.")
    mode.add_argument("--onnx-ocr", action="store_true", help="Évalue les lecteurs préentraînés FastPlateOCR.")
    parser.add_argument("--refine-ocr", action="store_true", help="Examine plusieurs recadrages quand la lecture est incertaine.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--line-ocr", action="store_true", help="Vérifie la lecture avec un second moteur ONNX.")
    args = parser.parse_args()
    if args.line_ocr and not (args.onnx_ocr and args.refine_ocr):
        parser.error("--line-ocr exige --onnx-ocr et --refine-ocr.")
    if args.refine_ocr and not args.onnx_ocr:
        parser.error("--refine-ocr exige --onnx-ocr.")
    if args.onnx_ocr and (args.command != "evaluate" or args.classifier):
        parser.error("--onnx-ocr exige evaluate et prend ses propres poids OCR.")
    splits = reference_splits()
    classifier = args.classifier or (TUNED_CLASSIFIER if args.tuned else CLASSIFIER)
    if args.command == "train":
        result = train(splits["train"], classifier, args.tuned)
    else:
        result = evaluate(splits[args.split], args.weights, classifier, args.split, args.tuned, args.onnx_ocr, args.refine_ocr, args.line_ocr)
    print(json.dumps({k: v for k, v in result.items() if k != "plates"}, indent=2))


if __name__ == "__main__":
    main()
