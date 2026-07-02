"""
Weather awareness module for driver safety.

Fetches current weather from OpenWeatherMap and generates alerts for:
  - Rain
  - Fog / low visibility

Always shows current weather status on screen.
Only alerts with voice when rain or fog detected.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import requests

from voice_alerts import voice_alert_manager
from utils import draw_text


@dataclass
class WeatherConfig:
    api_key_env_var: str = "OPENWEATHERMAP_API_KEY"
    units: str = "metric"
    fetch_every_sec: int = 60
    alert_cooldown_sec: int = 30

    # Visibility threshold for "low visibility" in meters
    low_visibility_m: int = 1000


def _compute_weather_alert(weather_json: dict, low_visibility_m: int) -> Tuple[bool, bool]:
    """
    Returns:
      (is_rain, is_fog_or_low_visibility)
    """
    is_rain = False
    is_fog = False

    weather_list = weather_json.get("weather", []) or []
    main_conditions = [w.get("main", "").lower() for w in weather_list if isinstance(w, dict)]

    if any(cond in ("rain", "drizzle") for cond in main_conditions):
        is_rain = True
    if any(cond in ("thunderstorm",) for cond in main_conditions):
        is_rain = True

    if any(cond in ("fog", "mist", "haze") for cond in main_conditions):
        is_fog = True

    visibility = weather_json.get("visibility", None)
    if visibility is not None:
        try:
            visibility_m = float(visibility)
            if visibility_m < float(low_visibility_m):
                is_fog = True
        except (TypeError, ValueError):
            pass

    return is_rain, is_fog


class WeatherAwareness:
    """
    Maintains weather state and triggers alerts with cooldown.
    Always shows weather status on screen.
    """

    def __init__(self, city: str, cfg: Optional[WeatherConfig] = None):
        self.city = city
        self.cfg = cfg or WeatherConfig()

        self._last_fetch_time: float = 0.0
        self._last_alert_time: float = 0.0

        # Always keep last known status so screen never goes blank
        self._current_status: str = "Weather: Loading..."
        self._is_rain: bool = False
        self._is_fog: bool = False

    def _fetch_weather(self) -> dict:
        api_key = os.getenv(self.cfg.api_key_env_var)

        if not api_key:
            return {
                "weather": [{"description": "Weather unavailable"}],
                "main": {"temp": 0},
                "visibility": 10000,
            }

        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {"q": self.city, "appid": api_key, "units": self.cfg.units}

        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def update_and_get_message(self) -> str:
        """
        Always returns a weather status string to show on screen.
        Also triggers voice alerts when rain or fog detected.
        """
        now = time.time()

        # Fetch periodically — not every frame
        if now - self._last_fetch_time >= self.cfg.fetch_every_sec:
            self._last_fetch_time = now
            try:
                weather_json = self._fetch_weather()
                self._is_rain, self._is_fog = _compute_weather_alert(
                    weather_json, self.cfg.low_visibility_m
                )

                # Get temperature and description
                temp = weather_json.get("main", {}).get("temp", None)
                weather_list = weather_json.get("weather", [])
                description = ""
                if weather_list:
                    description = weather_list[0].get("description", "").title()

                # Build status string
                if temp is not None:
                    self._current_status = f"{self.city.title()}: {description}, {temp:.1f}C"
                else:
                    self._current_status = f"{self.city.title()}: {description}"

                print(f"[WEATHER] {self._current_status} rain={self._is_rain} fog={self._is_fog}")

            except Exception as e:
                print(f"[WEATHER DEBUG] Failed to fetch: {e}")
                # Keep showing last known status — do not blank the screen

        # Build alert message if rain or fog
        alert_message = ""
        voice_key = None

        if self._is_rain:
            alert_message = "Rain — Drive Slowly"
            voice_key = "weather_rain"
        elif self._is_fog:
            alert_message = "Fog — Low Visibility"
            voice_key = "weather_fog"

        # Trigger voice alert with cooldown
        if alert_message and (now - self._last_alert_time >= self.cfg.alert_cooldown_sec):
            self._last_alert_time = now
            if voice_key is not None:
                voice_alert_manager.speak(voice_key, alert_message)

        # Always return something to display on screen
        if alert_message:
            return f"{self._current_status} | {alert_message}"
        return self._current_status

    def draw(self, frame, message: str, pos: tuple[int, int] = (10, 210)) -> None:
        """Draw weather message on the frame."""
        if not message:
            return
        draw_text(frame, message, pos, color=(255, 255, 0), scale=0.65, thickness=2)