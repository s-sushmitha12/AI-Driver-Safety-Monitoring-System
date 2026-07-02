"""
Voice Alert Manager

Provides non-blocking, cooldown-limited voice alerts using pyttsx3.
Each alert type (drowsiness, yawn, distraction, phone, etc.) shares a
global cooldown window so that alerts are not spammed.
"""

import threading
import time
from typing import Dict

try:
    import pyttsx3
except ImportError:  # pragma: no cover - optional dependency
    pyttsx3 = None  # type: ignore


class VoiceAlertManager:
    """
    Central manager for text-to-speech alerts.

    - Uses a per-alert-type cooldown so messages are not repeated too often.
    - Runs the TTS engine in a background thread so the video feed is not blocked.
    """

    def __init__(self, cooldown_seconds: float = 4.0):
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_time: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _speak_worker(self, message: str) -> None:
        """Worker that runs pyttsx3 in a separate thread."""
        if pyttsx3 is None:
            # pyttsx3 not installed; fail gracefully.
            print("pyttsx3 is not installed. Skipping voice alert.")
            return

        try:
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
            engine.stop()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Voice alert error: {exc}")

    def speak(self, alert_key: str, message: str) -> None:
        """
        Trigger a voice alert if the cooldown has passed.

        Args:
            alert_key: Identifier for the type of alert
            message: Text to be spoken
        """
        now = time.time()
        with self._lock:
            last_time = self._last_alert_time.get(alert_key, 0.0)
            if now - last_time < self.cooldown_seconds:
                return
            self._last_alert_time[alert_key] = now

        # Run TTS in a background thread so we don't block the main loop.
        thread = threading.Thread(
            target=self._speak_worker, args=(message,), daemon=True
        )
        thread.start()


# Global instance used across the project
voice_alert_manager = VoiceAlertManager()

