"""
AI-Based Multi-Behavior Driver Safety Monitoring System
=======================================================

This is the main file of the advanced driver monitoring project.

What this script does:
  1. Opens your webcam using OpenCV.
  2. Integrates multiple detection modules:
       - Drowsiness detection (EAR + yawning)
       - Head pose detection (looking direction)
       - Phone usage detection
       - Risk score calculation
  3. Shows comprehensive UI overlays with all statuses.
  4. Generates a trip summary report when you press 'q'.

Run this file with:

    python main.py
"""

import cv2
import os
from drowsiness_detector import DrowsinessDetector
from head_pose import HeadPoseDetector
from phone_detector import PhoneDetector
from phone_call_detector import PhoneCallDetector
from weather_awareness import WeatherAwareness
from risk_manager import RiskManager
from utils import draw_text, enhance_for_low_light

def main() -> None:
    """
    Main function that orchestrates all detection modules.

    It sets up the webcam, initializes all detectors, processes each frame,
    and generates a trip report when the user quits.
    """
    # Initialize all detection modules
    print("Initializing detection modules...")
    drowsiness_detector = DrowsinessDetector()
    head_pose_detector = HeadPoseDetector()
    phone_detector = PhoneDetector()
    phone_call_detector = PhoneCallDetector()
    risk_manager = RiskManager()

    print("All modules initialized successfully.")

    # Open the default webcam
    cap = cv2.VideoCapture(0)

    # Make sure the webcam opened correctly
    if not cap.isOpened():
        print("Error: Could not open webcam. Make sure a camera is connected.")
        return

    print("Webcam opened successfully.")
    print("Press 'q' in the video window to quit and generate trip report.")

    # Weather settings
    # City name is required for OpenWeatherMap API calls.
    city = input("Enter city for weather awareness (e.g., London): ").strip()
    weather = WeatherAwareness(city)

    try:
        while True:
            # Read a frame from the webcam
            ret, frame = cap.read()

            # If the frame was not read correctly, stop the loop
            if not ret:
                print("Error: Failed to read frame from webcam.")
                break

            # Flip the frame horizontally so it feels like a mirror
            frame = cv2.flip(frame, 1)

            # Improve visibility in night/low light so all detections work reliably
            frame = enhance_for_low_light(frame)

            # ---- Step 1: Drowsiness Detection (includes EAR, yawning, basic head turn) ----
            drowsiness_info = drowsiness_detector.process_frame(frame)

            # Extract face landmarks for other detectors
            face_landmarks = drowsiness_info.get("face_landmarks")

            # ---- Step 2: Detailed Head Pose Detection ----
            head_pose_info = {}
            if face_landmarks is not None:
                head_pose_info = head_pose_detector.process_frame(frame, face_landmarks)
            else:
                draw_text(
                    frame,
                    "Head Pose: No Face Detected",
                    (10, 90),
                    color=(0, 0, 255),
                    scale=0.7,
                )

            # ---- Step 3: Phone Usage Detection ----
            # Update phone detector with face center (hand-near-face logic)
            if face_landmarks is not None:
                nose_tip = face_landmarks.landmark[4]
                phone_detector.update_face_center((nose_tip.x, nose_tip.y))
            else:
                phone_detector.update_face_center(None)

            phone_info = phone_detector.process_frame(
                frame, face_landmarks, head_pose_info=head_pose_info
            )

            # ---- Step 4: Update Risk Score ----
            # ---- Step 3b: Phone Call and Headphone Detection ----
            phone_call_info = phone_call_detector.process_frame(
                frame,
                drowsiness_info=drowsiness_info,
                face_landmarks=face_landmarks,
            )

            # ---- Step 4: Update Risk Score ----
            risk_manager.update_risk(
                is_drowsy=drowsiness_info.get("is_drowsy", False),
                is_yawning=drowsiness_info.get("is_yawning", False),
                is_phone_detected=phone_info.get("is_phone_detected", False)
                or phone_call_info.get("is_phone_call", False)
                or phone_call_info.get("is_headphone_talking", False),
                is_distracted=head_pose_info.get("is_distracted", False)
                or drowsiness_info.get("is_distracted", False),
            )

            # ---- Step 5: Draw Risk Score Display ----
            risk_manager.draw_risk_display(frame)

            # ---- Step 6: Draw Summary Status Panel ----
            height, width = frame.shape[:2]

            panel_height = 175
            overlay = frame.copy()
            cv2.rectangle(
                overlay,
                (width - 320, height - panel_height),
                (width, height),
                (0, 0, 0),
                -1,
            )
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            y_offset = height - panel_height + 25
            line_height = 25

            # Drowsiness status
            drowsy_status = "DROWSY" if drowsiness_info.get("is_drowsy") else "OK"
            drowsy_color = (0, 0, 255) if drowsiness_info.get("is_drowsy") else (0, 255, 0)
            draw_text(
                frame,
                f"Drowsiness: {drowsy_status}",
                (width - 310, y_offset),
                color=drowsy_color,
                scale=0.6,
            )

            # Yawning status
            yawning_status = "YAWNING" if drowsiness_info.get("is_yawning") else "OK"
            yawning_color = (0, 165, 255) if drowsiness_info.get("is_yawning") else (0, 255, 0)
            draw_text(
                frame,
                f"Yawning: {yawning_status}",
                (width - 310, y_offset + line_height),
                color=yawning_color,
                scale=0.6,
            )

            # Phone status
            phone_status = "DETECTED" if phone_info.get("is_phone_detected") else "OK"
            phone_color = (0, 0, 255) if phone_info.get("is_phone_detected") else (0, 255, 0)
            draw_text(
                frame,
                f"Phone: {phone_status}",
                (width - 310, y_offset + line_height * 2),
                color=phone_color,
                scale=0.6,
            )

            # Head pose status
            head_pose = head_pose_info.get("head_pose", "Unknown")
            pose_color = (
                (0, 255, 0)
                if head_pose == "Looking Forward"
                else (0, 165, 255)
            )
            draw_text(
                frame,
                f"Head: {head_pose}",
                (width - 310, y_offset + line_height * 3),
                color=pose_color,
                scale=0.6,
            )

            # Risk score in panel
            current_risk = int(risk_manager.get_current_risk())
            risk_color = (
                (0, 255, 0)
                if current_risk < 30
                else (0, 165, 255) if current_risk < 60 else (0, 0, 255)
            )
            draw_text(
                frame,
                f"Risk: {current_risk}/100",
                (width - 310, y_offset + line_height * 4),
                color=risk_color,
                scale=0.6,
                thickness=2,
            )

            # Weather alert (rain / fog)
            weather_msg = weather.update_and_get_message()
            draw_text(
                frame,
                weather_msg,
                (width - 310, y_offset + line_height * 5),
                color=(255, 255, 0),
                scale=0.5,
                thickness=1,
            )

            # Show the frame in a window
            cv2.imshow("AI-Based Multi-Behavior Driver Safety Monitoring", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # q or ESC key
                print("Quitting...")
                break

    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

        print("\nGenerating trip summary report...")
        report_path = risk_manager.generate_trip_report(
            weather_status=weather._current_status if hasattr(weather, '_current_status') else "Unavailable"
        )
        print(f"Trip report saved to: {report_path}")

        stats = risk_manager.get_statistics()
        print("\n" + "=" * 60)
        print("TRIP SUMMARY")
        print("=" * 60)
        print(f"Session Duration: {stats['session_duration_minutes']:.2f} minutes")
        print(f"Drowsy Events: {stats['drowsy_events']}")
        print(f"Yawns: {stats['yawns']}")
        print(f"Phone Usage Events: {stats['phone_events']}")
        print(f"Distraction Events: {stats['distraction_events']}")
        print(f"Final Risk Score: {stats['current_risk']:.1f}/100")
        print(f"Average Risk Score: {stats['average_risk']:.1f}/100")
        print("=" * 60)
        print("\nProgram closed cleanly.")


if __name__ == "__main__":
    main()
