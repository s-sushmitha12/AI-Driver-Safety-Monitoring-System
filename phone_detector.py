"""
Phone Usage Detection Module

This module detects if the driver is holding or looking at a phone.
It uses MediaPipe Hands to detect hand positions and checks if hands
are near the face region, which suggests phone usage.

This is a lightweight heuristic approach that works well in real-time.
"""

import time
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import cv2
import mediapipe as mp

from utils import normalized_to_pixel, draw_text
from voice_alerts import voice_alert_manager

# MediaPipe Hands solution
mp_hands = mp.solutions.hands


@dataclass
class PhoneDetectionConfig:
    """
    Configuration for phone detection sensitivity.
    """

    # How close (in normalized coordinates) a hand must be to the face to trigger phone detection
    face_hand_proximity_threshold: float = 0.10


    # How long (in seconds) phone usage must be detected before triggering warning
    phone_detection_time: float = 2.0

    # Region around face to check (normalized coordinates)
    # This defines a box around the face center
    face_region_size: float = 0.3


class PhoneDetector:
    """
    Detects phone usage by:
      1. Detecting hands using MediaPipe Hands
      2. Checking if hands are near the face region
      3. Tracking how long this condition persists
    """

    def __init__(self, config: PhoneDetectionConfig | None = None):
        self.config = config or PhoneDetectionConfig()

        # Initialize MediaPipe Hands
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Detect both hands
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Track when phone usage started
        self.phone_detected_start_time: float | None = None

        # Store face center for proximity checking
        self.face_center: Tuple[float, float] | None = None

        # Track previous phone detection state for debug logging
        self._was_phone_detected_last_frame: bool = False

    def update_face_center(self, face_center: Tuple[float, float] | None) -> None:
        """
        Update the face center position from face detection.
        This is called from the main processing loop.
        """
        self.face_center = face_center

    def _calculate_hand_center(self, hand_landmarks) -> Tuple[float, float]:
        """
        Calculate the center point of a hand from its landmarks.
        Uses the wrist (landmark 0) as a simple proxy for hand position.
        """
        wrist = hand_landmarks.landmark[0]
        return wrist.x, wrist.y

    def _is_hand_near_face(
        self, hand_center: Tuple[float, float], face_center: Tuple[float, float]
    ) -> bool:
        """
        Check if a hand is close enough to the face to suggest phone usage.

        Uses Euclidean distance in normalized coordinates.
        """
        if face_center is None:
            return False

        # Calculate distance between hand and face
        dx = hand_center[0] - face_center[0]
        dy = hand_center[1] - face_center[1]
        distance = (dx**2 + dy**2) ** 0.5

        return distance < self.config.face_hand_proximity_threshold

    def process_frame(
        self,
        frame,
        face_landmarks=None,
        head_pose_info: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        Process a single frame to detect phone usage.

        Args:
            frame: The video frame (BGR format)
            face_landmarks: Optional MediaPipe face landmarks to get face center

        Returns:
            Dictionary with:
                - is_phone_detected: bool
                - phone_detection_confidence: float (0-1)
        """
        height, width = frame.shape[:2]

        # Update face center if face landmarks are provided
        if face_landmarks is not None:
            # Use nose tip (landmark 4) as face center
            nose_tip = face_landmarks.landmark[4]
            self.face_center = (nose_tip.x, nose_tip.y)

        # Determine if the driver is looking down based on head pose info
        looking_down = False
        if head_pose_info is not None:
            head_pose = head_pose_info.get("head_pose", "")
            pitch_angle = head_pose_info.get("pitch_angle", 0.0)
            if head_pose == "Looking Down" or pitch_angle > 12.0:
                looking_down = True

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        is_phone_detected = False
        phone_detection_confidence = 0.0
        current_time = time.time()

        # Track if we see any hands and whether any are near the face.
        phone_condition_active = False
        hand_detected_anywhere = False
        hand_near_face_any = False

        if results.multi_hand_landmarks and self.face_center is not None:
            for hand_landmarks in results.multi_hand_landmarks:
                hand_center = self._calculate_hand_center(hand_landmarks)
                hand_detected_anywhere = True

                near_face = self._is_hand_near_face(hand_center, self.face_center)
                if near_face:
                    hand_near_face_any = True

                # Phone usage: hand near face OR (looking down + hand detected)
                # Phone usage: hand must be physically near face only
                if near_face:
                    phone_condition_active = True

                    if self.phone_detected_start_time is None:
                        self.phone_detected_start_time = current_time

                    elapsed = current_time - self.phone_detected_start_time
                    if elapsed >= self.config.phone_detection_time:
                        is_phone_detected = True
                        phone_detection_confidence = min(1.0, elapsed / 2.0)

                    # Draw hand landmarks for visualization
                    mp_drawing = mp.solutions.drawing_utils
                    mp_drawing_styles = mp.solutions.drawing_styles
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    # Draw line from hand to face center for debugging
                    hand_px = normalized_to_pixel(
                        hand_landmarks.landmark[0], width, height
                    )
                    face_px = (
                        int(self.face_center[0] * width),
                        int(self.face_center[1] * height),
                    )
                    if hand_px is not None and face_px is not None:
                        hand_px = (int(hand_px[0]), int(hand_px[1]))
                        face_px = (int(face_px[0]), int(face_px[1]))
                        cv2.line(frame, hand_px, face_px, (255, 0, 0), 2)

                    break

        if not phone_condition_active:
            self.phone_detected_start_time = None

        # Draw phone detection status on frame
        if is_phone_detected:
            draw_text(
                frame,
                "PHONE USAGE DETECTED",
                (10, 120),
                color=(0, 0, 255),
                scale=0.7,
                thickness=2,
            )

            voice_alert_manager.speak(
                alert_key="phone_usage",
                message="Phone usage detected. Do not use your phone while driving.",
            )

        self._was_phone_detected_last_frame = is_phone_detected

        return {
            "is_phone_detected": is_phone_detected,
            "phone_detection_confidence": phone_detection_confidence,
        }
