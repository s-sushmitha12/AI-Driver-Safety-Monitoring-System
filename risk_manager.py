"""
Risk Score Management Module

This module maintains a real-time risk score (0-100) based on various
driver behaviors and generates a trip summary report when the session ends.

Risk score increases when:
  - Eyes closed for long time
  - Yawning detected
  - Phone usage detected
  - Head turned away

Risk score decreases slowly when driver is attentive.
"""

import time
import cv2
import numpy as np  # if your code uses numpy for rectangles or points

from dataclasses import dataclass
from typing import Dict, Any
from datetime import datetime

from utils import draw_text


@dataclass
class RiskScoreConfig:
    """
    Configuration for risk score calculation.
    """

    # Discrete risk increments for each event type
    drowsiness_increment: float = 10.0
    yawning_increment: float = 5.0
    phone_usage_increment: float = 15.0
    distraction_increment: float = 8.0

    # How quickly risk decays per second when the driver is normal
    recovery_rate: float = 1.0

    # Risk score bounds
    min_risk: float = 0.0
    max_risk: float = 100.0


class RiskManager:
    """
    Manages risk score calculation and trip statistics.

    Tracks:
      - Current risk score (0-100)
      - Total drowsy events
      - Total yawns
      - Phone usage events
      - Average risk score
    """

    def __init__(self, config: RiskScoreConfig | None = None):
        self.config = config or RiskScoreConfig()

        # Current risk score
        self.current_risk: float = 0.0

        # Trip statistics
        self.drowsy_event_count: int = 0
        self.yawn_count: int = 0
        self.phone_event_count: int = 0
        self.distraction_event_count: int = 0

        # Track previous states to count events
        self.previous_drowsy: bool = False
        self.previous_yawning: bool = False
        self.previous_phone: bool = False
        self.previous_distracted: bool = False

        # Track risk scores for average calculation
        self.risk_history: list[float] = []

        # Recent risk scores for smoothing (rolling average over last 30 frames)
        self._recent_risks: list[float] = []

        # Per-event cooldown: do not apply the same increment more than once
        # within this many seconds. This keeps risk growth gradual.
        self.increment_cooldown: float = 5.0
        self._last_increment_time: dict[str, float] = {
            "drowsy": 0.0,
            "yawn": 0.0,
            "phone": 0.0,
            "distracted": 0.0,
        }

        # Session timing
        self.session_start_time: float = time.time()
        self.last_update_time: float = time.time()

    def update_risk(
        self,
        is_drowsy: bool,
        is_yawning: bool,
        is_phone_detected: bool,
        is_distracted: bool,
    ) -> None:
        """
        Update the risk score based on current driver behaviors.

        Args:
            is_drowsy: Whether drowsiness is detected
            is_yawning: Whether yawning is detected
            is_phone_detected: Whether phone usage is detected
            is_distracted: Whether distraction is detected
        """
        current_time = time.time()
        delta_time = current_time - self.last_update_time
        self.last_update_time = current_time

        # Count events (when state changes from False to True)
        if is_drowsy and not self.previous_drowsy:
            self.drowsy_event_count += 1
        if is_yawning and not self.previous_yawning:
            self.yawn_count += 1
        if is_phone_detected and not self.previous_phone:
            self.phone_event_count += 1
        if is_distracted and not self.previous_distracted:
            self.distraction_event_count += 1

        # Update previous states
        self.previous_drowsy = is_drowsy
        self.previous_yawning = is_yawning
        self.previous_phone = is_phone_detected
        self.previous_distracted = is_distracted

        # Calculate discrete risk increments with per-event cooldown.
        now = current_time
        risk_change = 0.0

        def can_increment(key: str) -> bool:
            return now - self._last_increment_time[key] >= self.increment_cooldown

        if is_drowsy and can_increment("drowsy"):
            risk_change += self.config.drowsiness_increment
            self._last_increment_time["drowsy"] = now

        if is_yawning and can_increment("yawn"):
            risk_change += self.config.yawning_increment
            self._last_increment_time["yawn"] = now

        if is_phone_detected and can_increment("phone"):
            risk_change += self.config.phone_usage_increment
            self._last_increment_time["phone"] = now

        if is_distracted and can_increment("distracted"):
            risk_change += self.config.distraction_increment
            self._last_increment_time["distracted"] = now

        # If no risks detected, slowly decrease risk score (recovery).
        if not (is_drowsy or is_yawning or is_phone_detected or is_distracted):
            risk_change -= self.config.recovery_rate * delta_time

        # Update raw risk score within bounds.
        self.current_risk += risk_change
        self.current_risk = max(
            self.config.min_risk,
            min(self.config.max_risk, self.current_risk),
        )

        # Rolling average smoothing over last 30 frames to avoid jitter.
        self._recent_risks.append(self.current_risk)
        if len(self._recent_risks) > 30:
            self._recent_risks.pop(0)
        if self._recent_risks:
            smoothed = sum(self._recent_risks) / len(self._recent_risks)
        else:
            smoothed = self.current_risk
        self.current_risk = smoothed

        # Store in history for average calculation
        self.risk_history.append(self.current_risk)

    def get_current_risk(self) -> float:
        """Get the current risk score."""
        return self.current_risk

    def get_average_risk(self) -> float:
        """Calculate the average risk score over the session."""
        if not self.risk_history:
            return 0.0
        return sum(self.risk_history) / len(self.risk_history)

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get all trip statistics.

        Returns:
            Dictionary with all statistics
        """
        session_duration = time.time() - self.session_start_time

        return {
            "session_duration_seconds": session_duration,
            "session_duration_minutes": session_duration / 60.0,
            "drowsy_events": self.drowsy_event_count,
            "yawns": self.yawn_count,
            "phone_events": self.phone_event_count,
            "distraction_events": self.distraction_event_count,
            "current_risk": self.current_risk,
            "average_risk": self.get_average_risk(),
        }

    def draw_risk_display(self, frame) -> None:
        """
        Draw the risk score and statistics on the video frame.

        Args:
            frame: The video frame to draw on
        """
        height, width = frame.shape[:2]

        # Determine color based on risk level
        if self.current_risk < 30:
            color = (0, 255, 0)  # Green (low risk)
        elif self.current_risk < 60:
            color = (0, 165, 255)  # Orange (medium risk)
        else:
            color = (0, 0, 255)  # Red (high risk)

        # Draw risk score (big, prominent)
        risk_text = f"Risk Score: {int(self.current_risk)}/100"
        draw_text(
            frame,
            risk_text,
            (width - 300, 30),
            color=color,
            scale=0.8,
            thickness=2,
        )

        # Draw risk bar (visual indicator)
        bar_width = 200
        bar_height = 20
        bar_x = width - 300
        bar_y = 60

        # Background (gray)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (50, 50, 50),
            -1,
        )

        # Risk level (colored)
        risk_width = int((self.current_risk / 100.0) * bar_width)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + risk_width, bar_y + bar_height),
            color,
            -1,
        )

        # Border
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (255, 255, 255),
            2,
        )

    def generate_trip_report(self, filename: str = "trip_report.txt", weather_status: str = "") -> str:
        """
        Generate a text report of the trip statistics.

        Args:
            filename: Name of the file to save the report
            weather_status: Current weather string from WeatherAwareness

        Returns:
            The full path to the saved report file
        """
        stats = self.get_statistics()

        # Format the report
        report_lines = [
            "=" * 60,
            "TRIP SUMMARY REPORT",
            "=" * 60,
            "",
            f"Session Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Session Duration: {stats['session_duration_minutes']:.2f} minutes",
            "",
            "--- Weather Conditions ---",
            f"Weather: {weather_status if weather_status else 'Unavailable'}",
            "",
            "--- Driver Behavior Events ---",
            f"Total Drowsy Events: {stats['drowsy_events']}",
            f"Total Yawns: {stats['yawns']}",
            f"Phone Usage Events: {stats['phone_events']}",
            f"Distraction Events: {stats['distraction_events']}",
            "",
            "--- Risk Assessment ---",
            f"Final Risk Score: {stats['current_risk']:.1f}/100",
            f"Average Risk Score: {stats['average_risk']:.1f}/100",
            "",
            "=" * 60,
        ]
        report_text = "\n".join(report_lines)

        # Save to file
        import os

        filepath = os.path.join(os.path.dirname(__file__), filename)
        with open(filepath, "w") as f:
            f.write(report_text)

        return filepath
