"""Geometric utilities for line intersection and spatial calculations."""

import numpy as np
from typing import Tuple, Optional, List


def ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    """
    Check if three points are in counter-clockwise order.

    Args:
        A, B, C: Points as (x, y) tuples

    Returns:
        True if points are counter-clockwise
    """
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def segments_intersect(p1: Tuple[float, float], p2: Tuple[float, float],
                       p3: Tuple[float, float], p4: Tuple[float, float]) -> bool:
    """
    Check if two line segments intersect.

    Args:
        p1, p2: Endpoints of first line segment (trajectory)
        p3, p4: Endpoints of second line segment (counting line)

    Returns:
        True if segments intersect
    """
    return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)


def cross_product(o: Tuple[float, float], a: Tuple[float, float],
                  b: Tuple[float, float]) -> float:
    """
    Calculate cross product of vectors OA and OB.

    Args:
        o: Origin point
        a: First point
        b: Second point

    Returns:
        Cross product value (positive = counter-clockwise, negative = clockwise)
    """
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def get_crossing_direction(p1: Tuple[float, float], p2: Tuple[float, float],
                           line_start: Tuple[float, float],
                           line_end: Tuple[float, float]) -> int:
    """
    Determine the direction of line crossing.

    Args:
        p1: Previous position
        p2: Current position
        line_start: Start point of counting line
        line_end: End point of counting line

    Returns:
        1 if crossing from left to right (entering)
        -1 if crossing from right to left (exiting)
        0 if no crossing
    """
    # Calculate which side of the line each point is on
    side1 = cross_product(line_start, line_end, p1)
    side2 = cross_product(line_start, line_end, p2)

    # If points are on opposite sides and segments intersect, determine direction
    if segments_intersect(p1, p2, line_start, line_end):
        if side1 < 0 and side2 >= 0:
            return 1  # Crossing from negative to positive side (entering)
        elif side1 >= 0 and side2 < 0:
            return -1  # Crossing from positive to negative side (exiting)

    return 0  # No crossing


def line_intersection_point(p1: Tuple[float, float], p2: Tuple[float, float],
                           p3: Tuple[float, float], p4: Tuple[float, float]
                           ) -> Optional[Tuple[float, float]]:
    """
    Calculate the intersection point of two line segments.

    Args:
        p1, p2: Endpoints of first line segment
        p3, p4: Endpoints of second line segment

    Returns:
        Intersection point as (x, y) tuple, or None if no intersection
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    # Calculate denominators
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

    if abs(denom) < 1e-10:  # Lines are parallel
        return None

    # Calculate intersection point using parametric equations
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

    # Check if intersection is within both line segments
    if 0 <= t <= 1 and 0 <= u <= 1:
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        return (x, y)

    return None


def point_to_line_distance(point: Tuple[float, float],
                          line_start: Tuple[float, float],
                          line_end: Tuple[float, float]) -> float:
    """
    Calculate perpendicular distance from point to line.

    Args:
        point: Point as (x, y)
        line_start: Line start point
        line_end: Line end point

    Returns:
        Perpendicular distance from point to line
    """
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end

    # Calculate using cross product formula
    numerator = abs((x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1))
    denominator = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    if denominator < 1e-10:  # Line is actually a point
        return np.sqrt((x0 - x1)**2 + (y0 - y1)**2)

    return numerator / denominator


def get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Get center point of bounding box.

    Args:
        bbox: Bounding box as (x1, y1, x2, y2)

    Returns:
        Center point as (cx, cy)
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return (cx, cy)


def get_bbox_bottom_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Get bottom center point of bounding box (useful for foot position).

    Args:
        bbox: Bounding box as (x1, y1, x2, y2)

    Returns:
        Bottom center point as (cx, bottom_y)
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    return (cx, y2)


def iou(bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.

    Args:
        bbox1: First bounding box as (x1, y1, x2, y2)
        bbox2: Second bounding box as (x1, y1, x2, y2)

    Returns:
        IoU value between 0 and 1
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2

    # Calculate intersection rectangle
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)

    if x2_i < x1_i or y2_i < y1_i:
        return 0.0  # No intersection

    # Calculate areas
    intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
    bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = bbox1_area + bbox2_area - intersection_area

    if union_area < 1e-10:
        return 0.0

    return intersection_area / union_area


def convert_bbox_to_xyxy(bbox: np.ndarray) -> np.ndarray:
    """
    Convert bounding box from [x, y, w, h] to [x1, y1, x2, y2] format.

    Args:
        bbox: Bounding box as [x, y, w, h] or [x, y, s, r] where s=area, r=aspect ratio

    Returns:
        Bounding box as [x1, y1, x2, y2]
    """
    if bbox.shape[0] == 4:
        x, y, w, h = bbox
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return np.array([x1, y1, x2, y2])
    elif bbox.shape[0] == 7:  # From Kalman filter [x, y, s, r, vx, vy, vs]
        x, y, s, r = bbox[:4]
        w = np.sqrt(s * r)
        h = s / w
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return np.array([x1, y1, x2, y2])
    else:
        return bbox


def convert_bbox_to_z(bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Convert bounding box from [x1, y1, x2, y2] to [x, y, s, r] format for Kalman filter.

    Args:
        bbox: Bounding box as (x1, y1, x2, y2)

    Returns:
        Bounding box as [x, y, s, r] where:
            x, y = center coordinates
            s = area
            r = aspect ratio (width/height)
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    x = x1 + w / 2.0
    y = y1 + h / 2.0
    s = w * h  # Area
    r = w / float(h) if h > 0 else 1.0  # Aspect ratio
    return np.array([x, y, s, r]).reshape((4, 1))


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Calculate Euclidean distance between two points.

    Args:
        p1: First point as (x, y)
        p2: Second point as (x, y)

    Returns:
        Euclidean distance
    """
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
