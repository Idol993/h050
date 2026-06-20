import json
from pathlib import Path
from typing import Dict, List

from config import PARAGRAPH_SPACING_RATIO


def _avg_line_height(text_blocks: List[Dict]) -> float:
    if not text_blocks:
        return 0.0
    heights = [block["bbox"]["height"] for block in text_blocks]
    return sum(heights) / len(heights)


def split_paragraphs(text_blocks: List[Dict]) -> List[Dict]:
    if not text_blocks:
        return []

    avg_height = _avg_line_height(text_blocks)
    spacing_threshold = avg_height * PARAGRAPH_SPACING_RATIO

    paragraphs = []
    current_paragraph = {
        "text": "",
        "confidence": [],
        "bbox": None,
        "lines": [],
    }

    sorted_blocks = sorted(text_blocks, key=lambda b: (b["bbox"]["y"], b["bbox"]["x"]))

    prev_y = None
    for block in sorted_blocks:
        y = block["bbox"]["y"]
        height = block["bbox"]["height"]
        text = block["text"]
        confidence = block["confidence"]

        if prev_y is not None and (y - prev_y) > spacing_threshold:
            if current_paragraph["lines"]:
                paragraphs.append(_finalize_paragraph(current_paragraph))
            current_paragraph = {
                "text": "",
                "confidence": [],
                "bbox": None,
                "lines": [],
            }

        current_paragraph["lines"].append(block)
        prev_y = y + height

    if current_paragraph["lines"]:
        paragraphs.append(_finalize_paragraph(current_paragraph))

    return paragraphs


def _finalize_paragraph(paragraph: Dict) -> Dict:
    lines = paragraph["lines"]
    if not lines:
        return {"text": "", "confidence": 0.0, "bbox": None}

    text_parts = []
    confidences = []
    x_min = float("inf")
    y_min = float("inf")
    x_max = float("-inf")
    y_max = float("-inf")

    for line in lines:
        text_parts.append(line["text"])
        confidences.append(line["confidence"])
        bbox = line["bbox"]
        x_min = min(x_min, bbox["x"])
        y_min = min(y_min, bbox["y"])
        x_max = max(x_max, bbox["x"] + bbox["width"])
        y_max = max(y_max, bbox["y"] + bbox["height"])

    return {
        "text": "".join(text_parts),
        "confidence": sum(confidences) / len(confidences) if confidences else 0.0,
        "bbox": {
            "x": x_min,
            "y": y_min,
            "width": x_max - x_min,
            "height": y_max - y_min,
        },
    }


def build_page_result(page_num: int, text_blocks: List[Dict]) -> Dict:
    paragraphs = split_paragraphs(text_blocks)
    avg_confidence = (
        sum(p["confidence"] for p in paragraphs) / len(paragraphs)
        if paragraphs
        else 0.0
    )
    return {
        "page": page_num,
        "paragraphs": paragraphs,
        "average_confidence": avg_confidence,
    }


def save_json_output(pages_result: List[Dict], output_path: str) -> None:
    output = {
        "total_pages": len(pages_result),
        "pages": pages_result,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


def save_text_output(pages_result: List[Dict], output_path: str) -> None:
    lines = []
    for page in pages_result:
        page_num = page["page"]
        lines.append(f"--- Page {page_num} ---")
        for para in page["paragraphs"]:
            lines.append(para["text"])
            lines.append("")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def merge_json_files(input_dir: str, output_file: str) -> None:
    input_path = Path(input_dir)
    json_files = sorted(input_path.glob("*.json"))

    all_results = []
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        all_results.append({
            "filename": jf.stem,
            "data": data,
        })

    output = {
        "total_files": len(all_results),
        "files": all_results,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
