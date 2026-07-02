"""
Behavior-based Earpod Distraction Detection

Since earpods are too small to detect reliably with simple vision,
we infer possible earpod-based distraction from:
  - Continuous mouth movement (speaking)
  - Persistent head tilt to one side
  - Absence of confirmed phone usage
"""

import time
from collections import deque
from typing import Dict, Any

from utils import draw_text


class DistractionDetector:
    """
    High-level behavioral inference for "earpod conversation":

    Trigger conditions:
      1. MAR (Mouth Aspect Ratio) high (speaking) for >3 seconds
      2. Head yaw angle > 10 degrees (tilt left/right) persistently
      3. NO phone detected by the phone detector
      4. Stable for at least 30 frames
      5. 10-second cooldown between triggers
    """

    def __init__(self, mar_threshold: float = 0.70):
        self.mar_threshold = mar_threshold

        self._mar_window = deque(maxlen=5)
        self._speaking_frame_count = 0
        self._speaking_start_time: float | None = None

        self._head_tilt_frame_count = 0

        self._last_alert_time: float = 0.0
        self.cooldown_sec: float = 10.0

    def process_frame(
        self,
        frame,
        drowsiness_info: Dict[str, Any],
        head_pose_info: Dict[str, Any],
        phone_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Process a frame to infer possible earpod-based distraction.

        Args:
            frame: Current video frame (for drawing overlays)
            drowsiness_info: Output dict from DrowsinessDetector
            head_pose_info: Output dict from HeadPoseDetector
            phone_info: Output dict from PhoneDetector
        """
        now = time.time()

        # --- 1. Mouth movement (speaking) ---
        mar = float(drowsiness_info.get("mar", 0.0))
        self._mar_window.append(mar)
        smoothed_mar = (
            sum(self._mar_window) / len(self._mar_window)
            if self._mar_window
            else mar
        )

        speaking = smoothed_mar > self.mar_threshold
        if speaking:
            self._speaking_frame_count += 1
            if self._speaking_start_time is None:
                self._speaking_start_time = now
        else:
            self._speaking_frame_count = 0
            self._speaking_start_time = None

        speaking_duration = (
            0.0
            if self._speaking_start_time is None
            else now - self._speaking_start_time
        )

        # --- 2. Head tilt ---
        yaw_angle = float(head_pose_info.get("yaw_angle", 0.0))
        head_tilt = abs(yaw_angle) > 20.0
        if head_tilt:
            self._head_tilt_frame_count += 1
        else:
            self._head_tilt_frame_count = 0

        # --- 3. Phone status ---
        phone_detected = bool(phone_info.get("is_phone_detected", False))

        # --- 4. Stability requirements ---
        speaking_stable = (
            speaking_duration >= 3.0 and self._speaking_frame_count >= 30
        )
        tilt_stable = self._head_tilt_frame_count >= 30

        triggered = (
            speaking_stable
            and tilt_stable
            and not phone_detected
            and (now - self._last_alert_time >= self.cooldown_sec)
        )

        if triggered:
            self._last_alert_time = now

            # On-screen indicator
            draw_text(
                frame,
                "Possible Earpod Conversation",
                (10, 210),
                color=(0, 165, 255),
                scale=0.7,
                thickness=2,
            )

        # Clean debug print with requested format
        print(
            "[EARPOD DEBUG]",
            f"speaking={speaking_stable}",
            f"tilt_angle={yaw_angle:.1f}",
            f"triggered={triggered}",
        )

        return {
            "earpod_distraction": triggered,
            "speaking_stable": speaking_stable,
            "tilt_stable": tilt_stable,
        }

