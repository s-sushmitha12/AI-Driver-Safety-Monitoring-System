"""
Utility functions used by the drowsiness detection project.

These small helper functions keep `main.py` and `drowsiness_detector.py`
clean and easy to read, which is great for beginners.
"""

import math
from typing import Tuple, List

import cv2
import numpy as np


def enhance_for_low_light(frame):
    """
    Improve visibility in night or low light so face and hand detection work better.
    Uses CLAHE on the luminance channel (LAB) and light gamma correction.
    Returns a new BGR frame; safe to call every frame in the main loop.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    # Slight gamma to brighten dark regions
    gamma = 1.15
    inv_gamma = 1.0 / gamma
    table = ((np.arange(256) / 255.0) ** inv_gamma * 255).astype(np.uint8)
    out = cv2.LUT(out, table)
    return out


def euclidean_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """
    Calculate the Euclidean distance between two 2D points.

    Both points are (x, y) pixel coordinates.
    """
    return math.hypot(point1[0] - point2[0], point1[1] - point2[1])


def eye_aspect_ratio(eye_points: List[Tuple[float, float]]) -> float:
    """
    Calculate the Eye Aspect Ratio (EAR).

    EAR is a number that becomes smaller when the eye closes.
    We use 6 points around the eye:
        p1 (left corner), p2 (top left), p3 (top right),
        p4 (right corner), p5 (bottom right), p6 (bottom left)

    Formula from the original paper:
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

    The result is:
      - High (around 0.3 or more) when the eye is open
      - Low (around 0.2 or less) when the eye is closed
    """
    if len(eye_points) != 6:
        raise ValueError("eye_points must contain exactly 6 (x, y) points.")

    p1, p2, p3, p4, p5, p6 = eye_points

    # Vertical distances
    dist_2_6 = euclidean_distance(p2, p6)
    dist_3_5 = euclidean_distance(p3, p5)

    # Horizontal distance
    dist_1_4 = euclidean_distance(p1, p4)

    # Avoid division by zero just in case.
    if dist_1_4 == 0:
        return 0.0

    ear = (dist_2_6 + dist_3_5) / (2.0 * dist_1_4)
    return ear


def mouth_aspect_ratio(mouth_points: List[Tuple[float, float]]) -> float:
    """
    Calculate the Mouth Aspect Ratio (MAR).

    MAR is a number that becomes larger when the mouth opens (yawning).
    We use 6 points around the mouth:
        p1 (left corner), p2 (top left), p3 (top center),
        p4 (right corner), p5 (bottom right), p6 (bottom center)

    Formula:
        MAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

    The result is:
      - Low (around 0.2-0.3) when mouth is closed
      - High (around 0.5-0.7+) when mouth is open (yawning)
    """
    if len(mouth_points) != 6:
        raise ValueError("mouth_points must contain exactly 6 (x, y) points.")

    p1, p2, p3, p4, p5, p6 = mouth_points

    # Vertical distances
    dist_2_6 = euclidean_distance(p2, p6)
    dist_3_5 = euclidean_distance(p3, p5)

    # Horizontal distance
    dist_1_4 = euclidean_distance(p1, p4)

    # Avoid division by zero
    if dist_1_4 == 0:
        return 0.0

    mar = (dist_2_6 + dist_3_5) / (2.0 * dist_1_4)
    return mar


def normalized_to_pixel(
    landmark, image_width: int, image_height: int
) -> Tuple[float, float]:
    """
    Convert a MediaPipe normalized landmark to pixel coordinates.

    MediaPipe gives x and y values between 0 and 1 (relative to image size).
    We multiply by width and height to get real pixel positions.
    """
    x_px = landmark.x * image_width
    y_px = landmark.y * image_height
    return x_px, y_px


def draw_text(
    frame,
    text: str,
    org: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    scale: float = 0.7,
    thickness: int = 2,
):
    """
    Helper function to draw text on the OpenCV frame.

    This keeps our drawing code short and readable.
    """
    import cv2

    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )

