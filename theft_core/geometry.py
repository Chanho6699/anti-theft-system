"""bbox 연산 유틸. Box = (x1, y1, x2, y2)."""
from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np

from .types import Box


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def ioa(a: Box, b: Box) -> float:
    """a 면적 중 b와 겹친 비율."""
    aa = area(a)
    return intersect(a, b) / aa if aa > 0 else 0.0


def edge_distance(a: Box, b: Box) -> float:
    """두 박스 테두리 사이 거리 (겹치면 0)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def expand(b: Box, pad_x: float, pad_y: float) -> Box:
    return (b[0] - pad_x, b[1] - pad_y, b[2] + pad_x, b[3] + pad_y)


def expand_ratio(b: Box, ratio: float) -> Box:
    w, h = b[2] - b[0], b[3] - b[1]
    return expand(b, w * ratio, h * ratio)


def clip(b: Box, w: int, h: int) -> Box:
    return (min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h))


def scale(b: Box, s: float) -> Box:
    return (b[0] * s, b[1] * s, b[2] * s, b[3] * s)


def to_int(b: Box) -> Tuple[int, int, int, int]:
    return (int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])))


def boxes_mask(shape_hw: Tuple[int, int], boxes: Iterable[Box]) -> np.ndarray:
    """박스 영역 = 255 인 uint8 마스크."""
    m = np.zeros(shape_hw, np.uint8)
    h, w = shape_hw
    for b in boxes:
        x1, y1, x2, y2 = to_int(clip(b, w, h))
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = 255
    return m
