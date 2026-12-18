"""Small bounding-box and point helpers shared by every module."""
from __future__ import annotations

import math
from typing import Sequence

BBox = Sequence[float]  # x1, y1, x2, y2
Point = tuple[float, float]


def bbox_center(bbox: BBox) -> Point:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_width(bbox: BBox) -> float:
    return float(bbox[2] - bbox[0])


def bbox_height(bbox: BBox) -> float:
    return float(bbox[3] - bbox[1])


def foot_position(bbox: BBox) -> Point:
    """Bottom-centre of the box: where the player touches the ground."""
    x1, _, x2, y2 = bbox
    return (x1 + x2) / 2.0, float(y2)


def distance(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
