from typing import Dict, List

import numpy as np

from config import DEFAULT_LANG, LOW_CONFIDENCE_THRESHOLD


class OCREngine:
    _instances: Dict[str, "OCREngine"] = {}

    def __new__(cls, lang: str = DEFAULT_LANG):
        if lang not in cls._instances:
            instance = super().__new__(cls)
            instance._initialized = False
            cls._instances[lang] = instance
        return cls._instances[lang]

    def __init__(self, lang: str = DEFAULT_LANG):
        if self._initialized:
            return
        self.lang = lang
        self._ocr = None
        self._initialized = True

    def _get_ocr(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR

            use_angle_cls = True
            if self.lang == "ch+en":
                lang_code = "ch"
            else:
                lang_code = self.lang

            self._ocr = PaddleOCR(
                use_angle_cls=use_angle_cls,
                lang=lang_code,
                show_log=False,
            )
        return self._ocr

    def recognize(self, image: np.ndarray) -> List[Dict]:
        ocr = self._get_ocr()
        result = ocr.ocr(image, cls=True)

        text_blocks = []
        if not result or not result[0]:
            return text_blocks

        for line in result[0]:
            bbox = line[0]
            text = line[1][0]
            confidence = float(line[1][1])

            x_coords = [point[0] for point in bbox]
            y_coords = [point[1] for point in bbox]
            x_min = min(x_coords)
            y_min = min(y_coords)
            x_max = max(x_coords)
            y_max = max(y_coords)

            text_blocks.append({
                "text": text,
                "confidence": confidence,
                "bbox": {
                    "x": x_min,
                    "y": y_min,
                    "width": x_max - x_min,
                    "height": y_max - y_min,
                },
                "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
            })

        text_blocks.sort(key=lambda b: (b["bbox"]["y"], b["bbox"]["x"]))
        return text_blocks


def get_ocr_engine(lang: str = DEFAULT_LANG) -> OCREngine:
    return OCREngine(lang=lang)
