"""
Phone Call Detection Module
- If mouth moves continuously for 30 seconds = phone call
- Yawning is excluded so it never conflicts with drowsiness detection
- YOLO checks if physical phone is visible for faster detection
"""

import time
from dataclasses import dataclass
from typing import Dict, Any

from utils import draw_text
from voice_alerts import voice_alert_manager


@dataclass
class PhoneCallConfig:
    # Mouth must open this much to count as speaking (below yawn level)
    talking_mar_threshold: float = 0.25

    # Total speaking seconds needed to trigger alert
    call_detect_seconds: float = 30.0

    # Pause allowed between words/sentences
    max_pause_gap_sec: float = 3.0

    # YOLO confidence for physical phone
    yolo_confidence: float = 0.50

    # Cooldown between repeated alerts
    alert_cooldown_sec: float = 15.0


class PhoneCallDetector:

    def __init__(self, config: PhoneCallConfig | None = None):
        self.config = config or PhoneCallConfig()

        # Load YOLO for physical phone detection only
        try:
            from ultralytics import YOLO
            self.model = YOLO("yolov8n.pt")
            print("[PhoneCallDetector] YOLOv8n loaded.")
        except Exception as e:
            self.model = None
            print(f"[PhoneCallDetector] YOLO not loaded: {e}")

        # Talk time tracking
        self._talk_accumulated: float = 0.0
        self._last_talk_timestamp: float | None = None

        # Physical phone timer
        self._phone_visible_start: float | None = None

        # Alert cooldown
        self._last_alert_time: float = 0.0

    def _detect_physical_phone(self, frame) -> bool:
        if self.model is None:
            return False
        results = self.model(frame, verbose=False, conf=self.config.yolo_confidence)
        detections = results[0].boxes
        if detections is None:
            return False
        for box in detections:
            label = self.model.names[int(box.cls[0])].lower()
            if label == "cell phone":
                return True
        return False

    def process_frame(
        self,
        frame,
        drowsiness_info: Dict[str, Any],
        face_landmarks=None,
    ) -> Dict[str, Any]:

        now = time.time()

        # Get MAR and yawn state from drowsiness_detector — dont recalculate
        mar = float(drowsiness_info.get("mar", 0.0))
        is_yawning = bool(drowsiness_info.get("is_yawning", False))

        # Speaking = mouth open enough BUT not a yawn
        # This ensures zero conflict with yawn detection
        is_speaking = (
            mar > self.config.talking_mar_threshold
            and not is_yawning
        )

        # --- Accumulate talk time ---
        if is_speaking:
            if self._last_talk_timestamp is not None:
                gap = now - self._last_talk_timestamp
                if gap <= self.config.max_pause_gap_sec:
                    self._talk_accumulated += gap
                else:
                    # Pause too long — reset
                    self._talk_accumulated = 0.0
            self._last_talk_timestamp = now
        else:
            if self._last_talk_timestamp is not None:
                silence = now - self._last_talk_timestamp
                if silence > self.config.max_pause_gap_sec:
                    # Long silence — reset
                    self._talk_accumulated = 0.0
                    self._last_talk_timestamp = None

        # --- Physical phone check ---
        phone_visible = self._detect_physical_phone(frame)

        # --- Decide if on call ---
        is_phone_call = False

        # Way 1: Physical phone visible + speaking for 2 sec
        if phone_visible and is_speaking:
            if self._phone_visible_start is None:
                self._phone_visible_start = now
            elif now - self._phone_visible_start >= 2.0:
                is_phone_call = True
        else:
            self._phone_visible_start = None

        # Way 2: Speaking continuously for 30 seconds
        if self._talk_accumulated >= self.config.call_detect_seconds:
            is_phone_call = True

        # --- Debug in terminal ---
        print(
            f"[CALL DEBUG] mar={mar:.2f} "
            f"speaking={is_speaking} "
            f"accumulated={self._talk_accumulated:.1f}s "
            f"phone={phone_visible} "
            f"call={is_phone_call}"
        )

        # --- Alert ---
        if is_phone_call:
            draw_text(
                frame,
                "PHONE CALL DETECTED",
                (10, 240), color=(0, 0, 255), scale=0.7, thickness=2,
            )
            if now - self._last_alert_time >= self.config.alert_cooldown_sec:
                self._last_alert_time = now
                self._talk_accumulated = 0.0
                voice_alert_manager.speak(
                    alert_key="phone_call",
                    message="You are on a phone call. Please focus on the road.",
                )
        else:
            # Show live counter on screen
            if self._talk_accumulated > 1.0:
                draw_text(
                    frame,
                    f"Talking: {self._talk_accumulated:.0f}s / {self.config.call_detect_seconds:.0f}s",
                    (10, 240), color=(0, 165, 255), scale=0.55, thickness=1,
                )

        return {
            "is_phone_call": is_phone_call,
            "phone_visible": phone_visible,
            "talk_accumulated": self._talk_accumulated,
        }

