"""Entraîne un classifieur de caractères sur les plaques transcrites dans le CSV."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.features import extract_features
from src.paths import MODELS_DIR, OUTPUTS_DIR
from src.preprocessing import load_image
from src.segment_chars import PLATES_DIR, REFERENCE_CSV, load_reference, segment_characters


def build_pipeline(clf_name: str, n_samples: int):
    classifiers = {
        "knn": KNeighborsClassifier(n_neighbors=min(3, n_samples), weights="distance"),
        "svm": SVC(C=10, kernel="rbf"),
    }
    return classifiers[clf_name]


def rotated_variants(char: np.ndarray) -> list[np.ndarray]:
    """Ajoute deux rotations légères aux seuls caractères d'entraînement."""
    padded = cv2.copyMakeBorder(char, 4, 4, 4, 4, cv2.BORDER_CONSTANT)
    height, width = padded.shape
    variants = []
    for angle in (-9, 9):
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        rotated = cv2.warpAffine(padded, transform, (width, height))
        x, y, w, h = cv2.boundingRect(rotated)
        variants.append(rotated[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2])
    return variants


def fit_classifier(aligned_train: list[tuple[str, list[np.ndarray]]], clf_name: str, feature_kind: str):
    train_chars = [char for _, chars in aligned_train for char in chars]
    train_labels = [label for text, _ in aligned_train for label in text]
    trained_classes = sorted(set(train_labels))
    if len(trained_classes) < 2:
        raise ValueError("L'entraînement requiert au moins deux classes de caractères segmentés.")

    augmented = [(variant, label) for char, label in zip(train_chars, train_labels)
                 for variant in rotated_variants(char)]
    augmented_chars, augmented_labels = map(list, zip(*augmented))
    model = build_pipeline(clf_name, len(train_chars) + len(augmented_chars))
    model.fit(
        extract_features(train_chars + augmented_chars, feature_kind),
        train_labels + augmented_labels,
    )

    return model, {
        "training_plates": len(aligned_train),
        "training_characters": len(train_chars),
        "augmented_training_characters": len(augmented_chars),
        "classes": trained_classes,
    }


def train_classifier(
    reference: Path, plates_dir: Path, clf_name: str, feature_kind: str, seed: int,
) -> dict:
    rows = load_reference(reference)
    groups = [Path(row["crop"]).stem.rsplit("_", 1)[0] for row in rows]
    if len(set(groups)) < 2:
        raise ValueError("La référence doit contenir au moins deux images sources.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_indices, test_indices = next(splitter.split(rows, groups=groups))

    samples = []
    for row in rows:
        text = row["text"].strip().upper()
        if re.fullmatch(r"[A-Z0-9]+", text) is None or len(text) != int(row["n_chars"]):
            raise ValueError(f"Transcription incohérente pour {row['crop']}")
        crop_path = plates_dir / row["crop"]
        chars = segment_characters(load_image(crop_path)) if crop_path.is_file() else []
        samples.append((text, chars))

    # Seules les segmentations avec le nombre attendu peuvent être alignées sur le texte.
    aligned_train = [
        samples[i] for i in train_indices if len(samples[i][0]) == len(samples[i][1])
    ]
    model, training = fit_classifier(aligned_train, clf_name, feature_kind)

    truth_chars, predicted_chars, plates = [], [], []
    for index in test_indices:
        text, chars = samples[index]
        prediction = "".join(model.predict(extract_features(chars, feature_kind))) if chars else ""
        if len(text) == len(chars):
            truth_chars.extend(text)
            predicted_chars.extend(prediction)
        plates.append({
            "crop": rows[index]["crop"], "expected": text, "predicted": prediction,
            "exact_match": text == prediction,
        })

    metrics = {
        "classifier": clf_name,
        "features": feature_kind,
        "seed": seed,
        **training,
        "test_plates": len(plates),
        "test_characters_aligned": len(truth_chars),
        "test_labels_unseen_in_training": sorted(set("".join(p["expected"] for p in plates)) - set(training["classes"])),
        "character_accuracy_aligned": float(accuracy_score(truth_chars, predicted_chars)) if truth_chars else None,
        "character_f1_macro_aligned": float(f1_score(truth_chars, predicted_chars, average="macro", zero_division=0))
        if truth_chars else None,
        "plate_exact_matches": sum(p["exact_match"] for p in plates),
        "plates": plates,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{clf_name}_{feature_kind}"
    joblib.dump(model, MODELS_DIR / f"{suffix}.joblib")
    (OUTPUTS_DIR / f"classifier_{suffix}_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE_CSV)
    parser.add_argument("--plates-dir", type=Path, default=PLATES_DIR)
    parser.add_argument("--clf", choices=["svm", "knn"], default="svm")
    parser.add_argument("--features", choices=["hog", "raw"], default="hog")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metrics = train_classifier(args.reference, args.plates_dir, args.clf, args.features, args.seed)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
