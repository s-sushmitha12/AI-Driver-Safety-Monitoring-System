"""
Core logic for drowsiness and distraction detection.

This file uses:
  - MediaPipe Face Mesh (deep learning model under the hood)
  - OpenCV for image handling and drawing
  - Simple math (Eye Aspect Ratio and head movement)

The idea:
  - If eyes stay closed for more than a set time (2 seconds),
    we consider the driver drowsy.
  - If the head is turned away from the center for more than
    a set time (2 seconds), we consider the driver distracted.
"""

import time
from dataclasses import dataclass
from typing import Dict, Any

import cv2
import mediapipe as mp

from utils import eye_aspect_ratio, mouth_aspect_ratio, normalized_to_pixel, draw_text
from voice_alerts import voice_alert_manager


mp_face_mesh = mp.solutions.face_mesh


@dataclass
class DetectionConfig:
    """
    Configuration values for the detection system.
    """

    # If EAR is below this value, we treat the eye as "closed".
    ear_threshold: float = 0.25

    # If MAR is above this value, we treat it as yawning.
    mar_threshold: float = 0.45

    # How long (in seconds) eyes must stay closed to trigger drowsiness.
    closed_eyes_time: float = 2.0

    # How long (in seconds) the head must stay turned to trigger distraction.
    head_turn_time: float = 2.0

    # How far the nose can move from the center before we say the head is "turned".
    head_turn_offset_threshold: float = 0.03


class DrowsinessDetector:
    """
    Class that:
      - Tracks face landmarks using MediaPipe Face Mesh.
      - Computes Eye Aspect Ratio (EAR).
      - Detects if eyes are closed for more than a threshold time.
      - Detects if the head is turned away for more than a threshold time.
      - Displays messages and triggers voice alerts.
    """

    def __init__(self, config: DetectionConfig | None = None):
        self.config = config or DetectionConfig()

        self._drowsy_alert_until: float = 0.0
        self._yawn_alert_until: float = 0.0
        self._distracted_alert_until: float = 0.0

        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Time when eyes first became closed (for 2-second rule)
        self.eye_closed_start_time: float | None = None
        self.head_turned_start_time: float | None = None

        self._was_yawning_last_frame: bool = False

        # Yawn frequency tracking
        self._yawn_count: int = 0
        self._yawn_window_start: float | None = None
        self._yawn_window_seconds: float = 60.0   # count yawns within 60 seconds
        self._yawn_alert_threshold: int = 3        # alert after 3 yawns
        self._yawn_alert_cooldown: float = 30.0    # wait 30s before alerting again
        self._last_yawn_alert_time: float = 0.0

    def process_frame(self, frame) -> Dict[str, Any]:
        """
        Process a single video frame.
        Returns a dictionary with EAR, MAR, is_drowsy, is_distracted, is_yawning, face_landmarks.
        """
        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        ear_value = 0.0
        mar_value = 0.0
        is_drowsy = False
        is_distracted = False
        is_yawning = False

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            landmarks = face_landmarks.landmark

            # Eye landmarks and EAR
            left_eye_indices = [33, 160, 158, 133, 153, 144]
            right_eye_indices = [263, 387, 385, 362, 380, 373]

            left_eye_points = [
                normalized_to_pixel(landmarks[i], width, height)
                for i in left_eye_indices
            ]
            right_eye_points = [
                normalized_to_pixel(landmarks[i], width, height)
                for i in right_eye_indices
            ]

            left_ear = eye_aspect_ratio(left_eye_points)
            right_ear = eye_aspect_ratio(right_eye_points)
            ear_value = (left_ear + right_ear) / 2.0

            # Mouth and MAR (yawning)
            mouth_indices = [61, 13, 14, 291, 17, 18]
            mouth_points = [
                normalized_to_pixel(landmarks[i], width, height)
                for i in mouth_indices
            ]
            mar_value = mouth_aspect_ratio(mouth_points)
            is_yawning = mar_value > self.config.mar_threshold

            # Head turn
            nose_landmark = landmarks[4]
            left_eye_outer = landmarks[left_eye_indices[0]]
            right_eye_outer = landmarks[right_eye_indices[0]]
            eye_mid_x = (left_eye_outer.x + right_eye_outer.x) / 2.0
            nose_x = nose_landmark.x
            nose_offset = nose_x - eye_mid_x
            head_turned = abs(nose_offset) > self.config.head_turn_offset_threshold

            # Drowsiness: eyes closed for at least closed_eyes_time (e.g. 2 sec)
            eyes_closed = ear_value < self.config.ear_threshold
            current_time = time.time()

            if eyes_closed:
                if self.eye_closed_start_time is None:
                    self.eye_closed_start_time = current_time
                elif current_time - self.eye_closed_start_time >= self.config.closed_eyes_time:
                    is_drowsy = True
            else:
                self.eye_closed_start_time = None

            # Distraction: head turned for at least head_turn_time
            if head_turned:
                if self.head_turned_start_time is None:
                    self.head_turned_start_time = current_time
                elif current_time - self.head_turned_start_time >= self.config.head_turn_time:
                    is_distracted = True
            else:
                self.head_turned_start_time = None

            # On-screen values
            draw_text(frame, f"EAR: {ear_value:.3f}", (10, 30), color=(0, 255, 0), scale=0.7)
            draw_text(frame, f"MAR: {mar_value:.3f}", (10, 60), color=(0, 255, 0), scale=0.7)

            if is_yawning:
                # Only count a new yawn on rising edge (when mouth first opens wide)
                # not every single frame it stays open
                if not self._was_yawning_last_frame:
                    current_time = time.time()

                    if self._yawn_window_start is None:
                        self._yawn_window_start = current_time
                        self._yawn_count = 1
                    else:
                        if current_time - self._yawn_window_start > self._yawn_window_seconds:
                            self._yawn_window_start = current_time
                            self._yawn_count = 1
                        else:
                            self._yawn_count += 1

                # Always show yawn count on screen silently — no alert yet
                draw_text(
                    frame, f"Yawns: {self._yawn_count}/{self._yawn_alert_threshold}",
                    (10, 180), color=(0, 165, 255), scale=0.6, thickness=1,
                )

                # Only alert when multiple yawns happen in short time
                current_time = time.time()
                if (
                    self._yawn_count >= self._yawn_alert_threshold
                    and current_time - self._last_yawn_alert_time >= self._yawn_alert_cooldown
                ):
                    self._last_yawn_alert_time = current_time
                    draw_text(
                        frame, f"WARNING: {self._yawn_count} YAWNS! Take a break!",
                        (10, 210), color=(0, 0, 255), scale=0.8, thickness=2,
                    )
                    voice_alert_manager.speak(
                        alert_key="yawning_frequent",
                        message="You have yawned multiple times. Please take a break.",
                    )
        else:
            self.eye_closed_start_time = None
            self.head_turned_start_time = None
            draw_text(frame, "No face detected", (10, 30), color=(0, 0, 255), scale=0.7)

        self._was_yawning_last_frame = is_yawning

        # Big alerts — stay on screen for 3 seconds
        height, width = frame.shape[:2]
        now = time.time()

        if is_drowsy:
            self._drowsy_alert_until = now + 3.0
        if is_distracted:
            self._distracted_alert_until = now + 3.0
        if is_yawning:
            self._yawn_alert_until = now + 3.0

        if now < self._drowsy_alert_until:
            draw_text(
                frame, "DROWSINESS DETECTED",
                (int(width * 0.05), int(height * 0.2)),
                color=(0, 0, 255), scale=1.0, thickness=3,
            )
            voice_alert_manager.speak(
                alert_key="drowsiness",
                message="Please open your eyes or take a break.",
            )

        if now < self._distracted_alert_until:
            draw_text(
                frame, "DISTRACTION DETECTED",
                (int(width * 0.05), int(height * 0.3)),
                color=(0, 0, 255), scale=1.0, thickness=3,
            )
            voice_alert_manager.speak(
                alert_key="distraction",
                message="Please keep your eyes on the road.",
            )

        if now < self._yawn_alert_until:
            draw_text(
                frame, "YAWNING DETECTED",
                (int(width * 0.05), int(height * 0.4)),
                color=(0, 165, 255), scale=1.0, thickness=3,
            )

        return {
            "ear": ear_value,
            "mar": mar_value,
            "is_drowsy": is_drowsy,
            "is_distracted": is_distracted,
            "is_yawning": is_yawning,
            "face_landmarks": results.multi_face_landmarks[0] if results.multi_face_landmarks else None,
        }
