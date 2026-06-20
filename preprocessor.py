import re
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from pdf2image import convert_from_path

from config import DEFAULT_DPI, POPPLER_PATH


def parse_page_range(page_str: Optional[str], total_pages: int) -> List[int]:
    if not page_str:
        return list(range(1, total_pages + 1))

    pages = set()
    for part in page_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            start = int(start) if start else 1
            end = int(end) if end else total_pages
            start = max(1, start)
            end = min(total_pages, end)
            pages.update(range(start, end + 1))
        else:
            page = int(part)
            if 1 <= page <= total_pages:
                pages.add(page)

    return sorted(pages)


def pdf_to_images(
    pdf_path: str,
    dpi: int = DEFAULT_DPI,
    page_range: Optional[str] = None,
) -> List[Tuple[int, np.ndarray]]:
    poppler_path = POPPLER_PATH.replace("\\", "/") + "/bin" if POPPLER_PATH else None

    images = convert_from_path(
        pdf_path,
        dpi=dpi,
        poppler_path=poppler_path,
    )

    total_pages = len(images)
    pages_to_process = parse_page_range(page_range, total_pages)

    result = []
    for page_num in pages_to_process:
        pil_image = images[page_num - 1]
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        result.append((page_num, cv_image))
        del pil_image

    del images
    return result


def grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def binarize(image: np.ndarray) -> np.ndarray:
    gray = grayscale(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _get_skew_angle(image: np.ndarray) -> float:
    gray = grayscale(image)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)
    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        rho, theta = line[0]
        angle = (theta * 180 / np.pi) - 90
        if abs(angle) < 45:
            angles.append(angle)

    if not angles:
        return 0.0

    return float(np.median(angles))


def deskew(image: np.ndarray) -> np.ndarray:
    angle = _get_skew_angle(image)
    if abs(angle) < 0.5:
        return image

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def preprocess_image(image: np.ndarray) -> np.ndarray:
    deskewed = deskew(image)
    binary = binarize(deskewed)
    return binary
