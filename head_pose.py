"""
Head Pose Detection Module

This module estimates the driver's head pose (looking direction) using
MediaPipe Face Mesh landmarks. It can detect:
  - Looking Forward
  - Looking Left
  - Looking Right
  - Looking Up
  - Looking Down

The approach uses 3D facial landmarks and calculates angles based on
key facial features like nose, eyes, and chin.
"""

import time
from dataclasses import dataclass
from typing import Dict, Any, Tuple

import cv2
import numpy as np

from utils import normalized_to_pixel, draw_text


@dataclass
class HeadPoseConfig:
    """
    Configuration for head pose detection thresholds.
    """

    # Thresholds for head pose angles (in degrees)
    yaw_threshold: float = 20.0  # Left/right turning
    pitch_threshold: float = 18.0  # Up/down tilting

    # How long (in seconds) head must be turned away to trigger distraction
    distraction_time: float = 2.0


class HeadPoseDetector:
    """
    Estimates head pose using facial landmarks.

    Uses a simple geometric approach:
      - Yaw (left/right): Based on nose position relative to eye centers
      - Pitch (up/down): Based on nose position relative to eye level
    """

    def __init__(self, config: HeadPoseConfig | None = None):
        self.config = config or HeadPoseConfig()

        # Track when head started turning away
        self.head_turned_start_time: float | None = None

        # Store previous pose for smoothing
        self.previous_pose: str = "Looking Forward"

    def _calculate_head_pose_angles(
        self, landmarks
    ) -> Tuple[float, float]:
        """
        Calculate yaw (left/right) and pitch (up/down) angles from landmarks.

        Returns:
            (yaw_angle, pitch_angle) in degrees
        """
        # Key landmark indices
        nose_tip_idx = 4
        left_eye_outer_idx = 33
        right_eye_outer_idx = 263
        left_eye_inner_idx = 133
        right_eye_inner_idx = 362
        chin_idx = 175

        # Get key points
        nose = landmarks[nose_tip_idx]
        left_eye_outer = landmarks[left_eye_outer_idx]
        right_eye_outer = landmarks[right_eye_outer_idx]
        left_eye_inner = landmarks[left_eye_inner_idx]
        right_eye_inner = landmarks[right_eye_inner_idx]
        chin = landmarks[chin_idx]

        # Calculate eye center (midpoint between inner eye corners)
        eye_center_x = (left_eye_inner.x + right_eye_inner.x) / 2.0
        eye_center_y = (left_eye_inner.y + right_eye_inner.y) / 2.0

        # Calculate eye width (distance between outer corners)
        eye_width = abs(right_eye_outer.x - left_eye_outer.x)

        # Yaw: horizontal offset of nose from eye center
        # Positive = right, Negative = left
        nose_offset_x = nose.x - eye_center_x
        # Normalize by eye width to get a ratio
        yaw_ratio = nose_offset_x / eye_width if eye_width > 0 else 0.0
        # Convert to approximate angle (rough estimate)
        yaw_angle = yaw_ratio * 45.0  # Scale factor for degrees

        # Pitch: vertical position of nose relative to eye level
        # Positive = down, Negative = up
        nose_offset_y = nose.y - eye_center_y
        # Use eye width as reference for normalization
        pitch_ratio = nose_offset_y / eye_width if eye_width > 0 else 0.0
        # Convert to approximate angle
        pitch_angle = pitch_ratio * 45.0

        return yaw_angle, pitch_angle

    def _determine_pose_direction(
        self, yaw_angle: float, pitch_angle: float
    ) -> str:
        """
        Determine the head pose direction based on angles.

        Returns:
            String describing the pose: "Looking Forward", "Looking Left", etc.
        """
        # Check yaw (left/right)
        if yaw_angle < -self.config.yaw_threshold:
            return "Looking Left"
        elif yaw_angle > self.config.yaw_threshold:
            return "Looking Right"

        # Check pitch (up/down)
        if pitch_angle < -self.config.pitch_threshold:
            return "Looking Up"
        elif pitch_angle > self.config.pitch_threshold:
            return "Looking Down"

        # Default: forward
        return "Looking Forward"

    def process_frame(
        self, frame, face_landmarks
    ) -> Dict[str, Any]:
        """
        Process a frame to estimate head pose.

        Args:
            frame: The video frame
            face_landmarks: MediaPipe face landmarks

        Returns:
            Dictionary with:
                - head_pose: str (pose direction)
                - yaw_angle: float
                - pitch_angle: float
                - is_distracted: bool (if looking away for too long)
        """
        landmarks = face_landmarks.landmark

        # Calculate angles
        yaw_angle, pitch_angle = self._calculate_head_pose_angles(landmarks)

        # Determine pose direction
        current_pose = self._determine_pose_direction(yaw_angle, pitch_angle)

        # Smooth the pose (avoid rapid switching)
        if current_pose == self.previous_pose or self.previous_pose == "Looking Forward":
            pose_to_show = current_pose
        else:
            # Keep previous pose for a moment to avoid flickering
            pose_to_show = self.previous_pose

        self.previous_pose = current_pose

        # Check if head is turned away (distracted)
        is_distracted = False
        current_time = time.time()

        if pose_to_show != "Looking Forward":
            if self.head_turned_start_time is None:
                self.head_turned_start_time = current_time
            elif (
                current_time - self.head_turned_start_time
                >= self.config.distraction_time
            ):
                is_distracted = True
        else:
            self.head_turned_start_time = None

        # Draw head pose information on frame
        height, width = frame.shape[:2]

        # Color based on pose
        if pose_to_show == "Looking Forward":
            color = (0, 255, 0)  # Green
        else:
            color = (0, 165, 255)  # Orange

        draw_text(
            frame,
            f"Head Pose: {pose_to_show}",
            (10, 90),
            color=color,
            scale=0.7,
            thickness=2,
        )

        # Show angles for debugging (optional)
        draw_text(
            frame,
            f"Yaw: {yaw_angle:.1f}°, Pitch: {pitch_angle:.1f}°",
            (10, 150),
            color=(200, 200, 200),
            scale=0.5,
            thickness=1,
        )

        return {
            "head_pose": pose_to_show,
            "yaw_angle": yaw_angle,
            "pitch_angle": pitch_angle,
            "is_distracted": is_distracted,
        }
