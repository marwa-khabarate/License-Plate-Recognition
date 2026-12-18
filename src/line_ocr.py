"""Second lecteur de plaques fondé sur les modèles ONNX de RapidOCR."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re

import cv2
import numpy as np

from src.onnx_plate_reader import verified_asset

MODEL_ROOT = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/"
MODEL_INFO = (
    ("en_v5.onnx", "PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx",
     "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8"),
    ("det_v4.onnx", "PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx",
     "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"),
)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _within_one_edit(first: str, second: str) -> bool:
    if len(first) > len(second):
        first, second = second, first
    if len(first) == len(second):
        return sum(a != b for a, b in zip(first, second)) <= 1
    if len(second) != len(first) + 1:
        return False
    i = next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), len(first))
    return first[i:] == second[i + 1:]


class LineOcr:
    def __init__(self) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        directory = Path.home() / ".cache" / "rapidocr-plate"
        self.rec, self.det = [
            ort.InferenceSession(
                str(verified_asset(directory / filename, MODEL_ROOT + url, digest)),
                sess_options=options, providers=["CPUExecutionProvider"],
            )
            for filename, url, digest in MODEL_INFO
        ]
        self.alphabet = ["", *self.rec.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        height, width = crop.shape[:2]
        scaled_width = min(320, max(8, math.ceil(48 * width / height)))
        resized = cv2.resize(crop, (scaled_width, 48)).astype(np.float32) / 127.5 - 1
        batch = np.zeros((1, 3, 48, 320), np.float32)
        batch[0, :, :, :scaled_width] = resized.transpose(2, 0, 1)
        probabilities = self.rec.run(None, {"x": batch})[0][0]
        labels = probabilities.argmax(axis=1)
        emitted = (labels != 0) & np.r_[True, labels[:-1] != labels[1:]]
        if not emitted.any():
            return "", 0.0
        text = "".join(self.alphabet[i] for i in labels[emitted]).upper()
        return re.sub(r"[^A-Z0-9]", "", text), float(probabilities[emitted].max(axis=1).mean())

    def words(self, crop: np.ndarray) -> list[tuple[str, float, float, float]]:
        height, width = crop.shape[:2]
        resized_height = min(704, max(32, round(16 * height / width) * 32))
        resized = cv2.resize(crop, (512, resized_height)).astype(np.float32) / 255
        batch = ((resized - MEAN) / STD).transpose(2, 0, 1)[None]
        scores = self.det.run(None, {"x": batch})[0][0, 0]
        contours, _ = cv2.findContours(np.uint8(scores > 0.3), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        words = []
        for contour in contours:
            if cv2.contourArea(contour) < 24:
                continue
            mask = np.zeros_like(scores, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, -1)
            if scores[mask == 1].mean() < 0.45:
                continue
            (cx, cy), (a, b), angle = cv2.minAreaRect(contour)
            if min(a, b) < 3:
                continue
            padding = min(a, b) * 0.65
            points = cv2.boxPoints(((cx, cy), (a + padding, b + padding), angle))
            points *= (width / 512, height / resized_height)
            left, right = np.argsort(points[:, 0]).reshape(2, 2)
            tl, bl = sorted(points[left], key=lambda point: point[1])
            tr, br = sorted(points[right], key=lambda point: point[1])
            word_width = round(max(np.linalg.norm(tl - tr), np.linalg.norm(bl - br)))
            word_height = round(max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br)))
            if min(word_width, word_height) < 3:
                continue
            target = [[0, 0], [word_width - 1, 0], [word_width - 1, word_height - 1], [0, word_height - 1]]
            transform = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32(target))
            patch = cv2.warpPerspective(crop, transform, (word_width, word_height), borderMode=cv2.BORDER_REPLICATE)
            if word_height > word_width * 1.4:
                patch = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
            word, confidence = self.read(patch)
            if word:
                words.append((word, confidence, cx / 512, cy / resized_height))
        return words

    def confirm(
        self, image: np.ndarray, box: tuple[int, int, int, int], current: str, log_confidence: float,
    ) -> str:
        x0, y0, x1, y1 = box
        original = image[y0:y1, x0:x1]
        recovered = self._recover_layout(original, current, log_confidence)
        if recovered:
            return recovered
        initial_word, initial_score = self.read(original)
        initial_disagreement = initial_score >= 0.94 and initial_word != current and _within_one_edit(current, initial_word)
        height, width = image.shape[:2]
        full_reads, rectified_reads = [], []
        for padding in (0, round((y1 - y0) * 0.15)):
            crop = image[max(0, y0 - padding):min(height, y1 + padding),
                         max(0, x0 - padding):min(width, x1 + padding)]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            contrast = cv2.createCLAHE(2.3, (4, 4)).apply(gray)
            sharpened = cv2.addWeighted(gray, 1.7, cv2.GaussianBlur(gray, (3, 3), 0), -0.7, 0)
            for patch in (crop, cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR),
                          cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)):
                if initial_disagreement:
                    full_reads.append(self.read(patch))
                words = sorted(self.words(patch), key=lambda block: block[2])
                if words:
                    rectified_reads.append(("".join(block[0] for block in words), float(np.mean([b[1] for b in words]))))

        if initial_disagreement:
            options = [
                (word, confidence) for word, confidence in full_reads + rectified_reads
                if self._compatible(current, word)
            ]
            agreed = self._agreement(options)
            if agreed:
                return agreed

        if current[-1:].isdigit():
            final_digit = [
                (word, confidence) for word, confidence in rectified_reads
                if word[:-1] == current[:-1] and word[-1:].isdigit()
            ]
            return self._agreement(final_digit) or current
        return current

    def _recover_layout(self, crop: np.ndarray, current: str, confidence: float) -> str:
        tail = re.fullmatch(r"[A-Z]{1,2}[0-9]{4}", current)
        standard = r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{3,4}"
        uncertain_prefix = (
            confidence < -0.30
            and re.match(r"[A-Z]{2}[0-9]{2}", current)
            and not re.fullmatch(standard, current)
        )
        if not (tail or uncertain_prefix):
            return ""

        results = []
        for scale in (2, 4):
            enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            blocks = self.words(enlarged)
            if tail:
                results.append(self._stacked_prefix(blocks, current))
            elif len(blocks) == 1:
                word, score, _, _ = blocks[0]
                if word[:4] == current[:4] and re.fullmatch(standard, word):
                    results.append((word, score))

        if len(results) != 2 or not results[0][0] or results[0][0] != results[1][0]:
            return ""
        minimum, maximum = sorted(score for _, score in results)
        return results[0][0] if minimum >= 0.82 and maximum >= 0.91 else ""

    @staticmethod
    def _stacked_prefix(blocks: list[tuple[str, float, float, float]], tail: str) -> tuple[str, float]:
        if len(blocks) != 3:
            return "", 0.0
        left_a, left_b, right = sorted(blocks, key=lambda block: block[2])
        top, bottom = sorted((left_a, left_b), key=lambda block: block[3])
        if (
            right[0] == tail
            and max(top[2], bottom[2]) <= 0.35
            and abs(top[2] - bottom[2]) <= 0.08
            and right[2] - max(top[2], bottom[2]) >= 0.25
            and bottom[3] - top[3] >= 0.15
            and re.fullmatch(r"[A-Z]{2}", top[0])
            and re.fullmatch(r"[0-9]{2}", bottom[0])
        ):
            return top[0] + bottom[0] + tail, (top[1] + bottom[1] + right[1]) / 3
        return "", 0.0

    @staticmethod
    def _compatible(current: str, word: str) -> bool:
        if len(word) < 4 or not _within_one_edit(current, word):
            return False
        digits = sum(c.isdigit() for c in current)
        return sum(c.isdigit() for c in word) >= digits or (digits == 1 and len(word) >= 5 and word.isalpha())

    @staticmethod
    def _agreement(reads: list[tuple[str, float]]) -> str:
        counts = Counter(word for word, score in reads if score >= 0.88)
        qualified = [(word, score) for word, score in reads if score >= 0.94 and counts[word] >= 2]
        return max(qualified, key=lambda result: result[1])[0] if qualified else ""
