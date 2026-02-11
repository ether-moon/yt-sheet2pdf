from __future__ import annotations

import cv2  # type: ignore
import numpy as np


def phash_64(gray: np.ndarray) -> np.ndarray:
    if gray.ndim != 2:
        raise ValueError("phash_64 expects a grayscale (2D) image.")
    img = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    img_f = np.float32(img) / 255.0
    dct = cv2.dct(img_f)
    block = dct[:8, :8].copy()

    flat = block.flatten()
    ac = flat[1:]
    median = np.median(ac)
    bits = ac > median
    return bits.astype(bool)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    if a.shape != b.shape:
        raise ValueError("hash shape mismatch")
    return int(np.count_nonzero(a != b))
