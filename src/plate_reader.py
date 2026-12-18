"""Lecture d'une plaque avec plusieurs segmentations et un SVM calibré."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from string import ascii_uppercase, digits

import cv2
import numpy as np
from sklearn.svm import SVC

from src.features import extract_features
from src.segment_chars import BinarizeParams, CharFilterParams, Segmentation, segment_plate
from src.train_classifier import rotated_variants

SEGMENTATION_SETTINGS = (
    (BinarizeParams(), CharFilterParams()),
    (BinarizeParams(method="otsu"), CharFilterParams()),
    (BinarizeParams(block_size=35, C=7), CharFilterParams()),
    (BinarizeParams(block_size=65, C=11), CharFilterParams()),
    (BinarizeParams(), CharFilterParams(height_tolerance=0.42)),
    (BinarizeParams(morph_kernel=1), CharFilterParams()),
)


@dataclass
class PlateReader:
    model: SVC

    def read(self, crop: np.ndarray) -> tuple[str, Segmentation | None]:
        candidates = []
        for bp, fp in SEGMENTATION_SETTINGS:
            segment = segment_plate(crop, bp=bp, fp=fp)
            if not (2 <= len(segment.chars) <= 12 and segment.lines <= 2):
                continue
            probabilities = self.model.predict_proba(extract_features(segment.chars, "hog"))
            text = "".join(self.model.classes_[probabilities.argmax(axis=1)])
            confidence = float(np.log(np.maximum(probabilities.max(axis=1), 1e-6)).mean())
            candidates.append((text, segment, confidence))

        if not candidates:
            return "", None

        def score(candidate: tuple[str, Segmentation, float]) -> float:
            text, _, confidence = candidate
            agreement = sum(other == text for other, _, _ in candidates) / len(candidates)
            # Une moyenne de confiance seule favorise les segmentations avec très peu de caractères.
            return confidence + 0.35 * agreement + 0.06 * min(len(text), 7)

        text, segment, _ = max(candidates, key=score)
        return text, segment


def synthetic_glyphs() -> tuple[list[np.ndarray], list[str]]:
    """Rend des glyphes en quatre polices OpenCV et deux épaisseurs de trait."""
    fonts = (
        cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX,
    )
    images, labels = [], []
    for letter, font, stroke in product(ascii_uppercase + digits, fonts, (2, 4)):
        canvas = np.zeros((64, 64), np.uint8)
        cv2.putText(canvas, letter, (7, 49), font, 1.7, 255, stroke, cv2.LINE_AA)
        x, y, width, height = cv2.boundingRect(canvas)
        images.append(canvas[max(0, y - 2):y + height + 2, max(0, x - 2):x + width + 2])
        labels.append(letter)
    return images, labels


def fit_plate_reader(aligned: list[tuple[str, list[np.ndarray]]]) -> tuple[PlateReader, dict]:
    real_chars, real_labels = [], []
    for text, chars in aligned:
        for label, char in zip(text, chars):
            real_chars.extend((char, *rotated_variants(char)))
            real_labels.extend((label,) * 3)
    if len(set(real_labels)) < 2:
        raise ValueError("L'entraînement requiert au moins deux classes réelles de caractères.")

    synthetic_chars, synthetic_labels = synthetic_glyphs()
    features = extract_features(real_chars + synthetic_chars, "hog")
    labels = real_labels + synthetic_labels
    weights = [1.0] * len(real_chars) + [0.33] * len(synthetic_chars)
    model = SVC(C=30, probability=True, random_state=42)
    model.fit(features, labels, sample_weight=weights)
    return PlateReader(model), {
        "training_plates": len(aligned),
        "training_characters": len(real_chars) // 3,
        "augmented_training_characters": 2 * len(real_chars) // 3,
        "synthetic_training_characters": len(synthetic_chars),
        "classes": model.classes_.tolist(),
    }
