"""Extraction de caractéristiques sur les caractères blancs sur fond noir."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog

CHAR_SIZE = 20


def normalize_char(char_img: np.ndarray, size: int = CHAR_SIZE) -> np.ndarray:
    """Centre et redimensionne un caractère en conservant ses proportions."""
    height, width = char_img.shape
    side = max(height, width)
    top = (side - height) // 2
    left = (side - width) // 2
    square = np.zeros((side, side), dtype=char_img.dtype)
    square[top:top + height, left:left + width] = char_img
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def raw_pixel_features(char_img: np.ndarray, size: int = CHAR_SIZE) -> np.ndarray:
    return normalize_char(char_img, size).ravel()


def hog_features(
    char_img: np.ndarray,
    size: int = CHAR_SIZE,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (5, 5),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    return hog(
        normalize_char(char_img, size), orientations=orientations,
        pixels_per_cell=pixels_per_cell, cells_per_block=cells_per_block,
        block_norm="L2-Hys",
    )


def extract_features(chars: list[np.ndarray], kind: str = "hog", size: int = CHAR_SIZE) -> np.ndarray:
    """Construit une ligne de caractéristiques par caractère."""
    extractor = {"raw": raw_pixel_features, "hog": hog_features}[kind]
    return np.stack([extractor(char, size) for char in chars])
