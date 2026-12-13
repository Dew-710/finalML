from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_curve


COLORS = {
    "ink": "#17212B",
    "muted": "#607080",
    "blue": "#176B87",
    "red": "#B23A32",
    "green": "#23734D",
    "paper": "#FFFFFF",
    "line": "#D9E0E5",
}
FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")
FONT_BOLD_PATH = Path("C:/Windows/Fonts/arialbd.ttf")


def _font(size: int, bold: bool = False):
    path = FONT_BOLD_PATH if bold else FONT_PATH
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def _canvas(width: int, height: int):
    image = Image.new("RGB", (width, height), COLORS["paper"])
    return image, ImageDraw.Draw(image)


def _text(draw, xy, text: str, size: int, color: str = COLORS["ink"], bold: bool = False, anchor: str | None = None):
    draw.text(xy, text, font=_font(size, bold), fill=color, anchor=anchor)


def _scale(value: float, minimum: float, maximum: float, start: float, end: float) -> float:
    return start + (value - minimum) / max(maximum - minimum, 1e-12) * (end - start)


def plot_target_distribution(target: pd.Series, output: Path) -> None:
    image, draw = _canvas(1000, 620)
    _text(draw, (500, 35), "Phân bố biến mục tiêu", 34, bold=True, anchor="ma")
    counts = target.value_counts().reindex([0, 1], fill_value=0)
    maximum = counts.max() * 1.15
    for center, label, color, count in zip(
        [340, 720], ["Không vỡ nợ", "Vỡ nợ"], [COLORS["blue"], COLORS["red"]], counts
    ):
        top = _scale(float(count), 0, maximum, 510, 120)
        draw.rectangle((center - 110, top, center + 110, 510), fill=color)
        _text(draw, (center, top - 12), f"{int(count):,}", 28, bold=True, anchor="ms")
        _text(draw, (center, 530), label, 24, anchor="ma")
    draw.line((130, 510, 900, 510), fill=COLORS["ink"], width=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def plot_roc_curve(target: np.ndarray, probability: np.ndarray, auc: float, output: Path) -> None:
    image, draw = _canvas(850, 720)
    _text(draw, (425, 30), f"Đường cong ROC - AUC = {auc:.3f}", 32, bold=True, anchor="ma")
    box = (120, 100, 760, 610)
    draw.line((box[0], box[3], box[2], box[3]), fill=COLORS["ink"], width=2)
    draw.line((box[0], box[1], box[0], box[3]), fill=COLORS["ink"], width=2)
    draw.line((box[0], box[3], box[2], box[1]), fill=COLORS["muted"], width=2)
    fpr, tpr, _ = roc_curve(target, probability)
    points = [
        (_scale(x, 0, 1, box[0], box[2]), _scale(y, 0, 1, box[3], box[1]))
        for x, y in zip(fpr, tpr)
    ]
    draw.line(points, fill=COLORS["blue"], width=5, joint="curve")
    _text(draw, (440, 655), "Tỷ lệ cảnh báo nhầm", 24, COLORS["muted"], anchor="ma")
    _text(draw, (18, 350), "Tỷ lệ phát hiện đúng", 22, COLORS["muted"], anchor="lm")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def plot_coefficients(coefficients: pd.DataFrame, output: Path, limit: int = 15) -> None:
    top = coefficients.head(limit).sort_values("coefficient")
    image, draw = _canvas(1400, 900)
    _text(draw, (700, 25), "Các hệ số có ảnh hưởng lớn nhất", 34, bold=True, anchor="ma")
    center = 900
    maximum = max(float(top["coefficient"].abs().max()), 1e-6)
    row_height = 48
    top_y = 100
    draw.line((center, 80, center, 830), fill=COLORS["ink"], width=2)
    for index, (_, row) in enumerate(top.iterrows()):
        y = top_y + index * row_height
        coefficient = float(row["coefficient"])
        width = abs(coefficient) / maximum * 360
        if coefficient >= 0:
            draw.rectangle((center, y, center + width, y + 30), fill=COLORS["red"])
        else:
            draw.rectangle((center - width, y, center, y + 30), fill=COLORS["green"])
        _text(draw, (500, y + 15), str(row["feature_label"]), 19, anchor="rm")
        _text(draw, (1350, y + 15), f"{coefficient:+.3f}", 18, bold=True, anchor="rm")
    _text(draw, (center - 180, 855), "Giảm rủi ro", 22, COLORS["green"], bold=True, anchor="ma")
    _text(draw, (center + 180, 855), "Tăng rủi ro", 22, COLORS["red"], bold=True, anchor="ma")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def plot_confusion_matrix(metrics: dict[str, float | int], output: Path) -> None:
    image, draw = _canvas(900, 650)
    _text(draw, (450, 30), "Ma trận nhầm lẫn tại ngưỡng 0,5", 32, bold=True, anchor="ma")
    values = [
        [int(metrics["true_negative"]), int(metrics["false_negative"])],
        [int(metrics["false_positive"]), int(metrics["true_positive"])],
    ]
    labels_x = ["Thực tế không vỡ nợ", "Thực tế vỡ nợ"]
    labels_y = ["Không cảnh báo", "Cảnh báo"]
    for column, label in enumerate(labels_x):
        _text(draw, (400 + column * 270, 130), label, 20, bold=True, anchor="ma")
    for row, label in enumerate(labels_y):
        _text(draw, (215, 245 + row * 180), label, 21, bold=True, anchor="rm")
        for column in range(2):
            x0 = 280 + column * 270
            y0 = 165 + row * 180
            fill = "#DDEFE4" if row == column else "#F7DEDA"
            draw.rectangle((x0, y0, x0 + 240, y0 + 150), fill=fill, outline=COLORS["line"], width=2)
            _text(draw, (x0 + 120, y0 + 75), f"{values[row][column]:,}", 36, bold=True, anchor="mm")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)

