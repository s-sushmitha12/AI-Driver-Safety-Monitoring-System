## AI-Based Multi-Behavior Driver Safety Monitoring System

This advanced Python project implements **real-time multi-behavior driver monitoring** using:

- **OpenCV** for webcam access and video processing
- **MediaPipe Face Mesh** (deep learning) for facial landmark detection
- **MediaPipe Hands** for hand/phone detection
- **Computer vision algorithms** for behavior analysis

The system monitors multiple driver behaviors simultaneously and calculates a real-time risk score.

---

### Features

#### 1. **Drowsiness Detection**
- Uses **Eye Aspect Ratio (EAR)** to detect when eyes are closed
- If eyes remain closed for more than **2 seconds**:
  - Shows **"DROWSINESS DETECTED"** alert
  - Plays an alarm sound (if `alarm.wav` is available)

#### 2. **Yawning Detection**
- Uses **Mouth Aspect Ratio (MAR)** to detect yawning
- Shows **"YAWNING DETECTED"** when mouth opens significantly

#### 3. **Head Pose Detection**
- Estimates head direction using facial landmarks:
  - **Looking Forward** (green)
  - **Looking Left** (orange)
  - **Looking Right** (orange)
  - **Looking Up** (orange)
  - **Looking Down** (orange)
- If head is turned away for more than **2 seconds**, triggers distraction warning

#### 4. **Phone Usage Detection**
- Uses **MediaPipe Hands** to detect hand positions
- Checks if hands are near the face region (suggesting phone usage)
- Shows **"PHONE USAGE DETECTED"** when detected for more than **1 second**

#### 5. **Real-Time Risk Score**
- Calculates a **risk score from 0-100** based on all behaviors:
  - Increases when drowsy, yawning, using phone, or distracted
  - Decreases slowly when driver is attentive
- Visual risk bar with color coding:
  - **Green** (0-30): Low risk
  - **Orange** (30-60): Medium risk
  - **Red** (60-100): High risk

#### 6. **Trip Summary Report**
- When you press **'q'** to quit, generates a detailed report:
  - Session duration
  - Total drowsy events
  - Total yawns
  - Phone usage events
  - Distraction events
  - Final and average risk scores
- Saves report as `trip_report.txt` in the project folder

---

### Project Structure

```text
Driver_Drowsiness_Project/
├── main.py                  # Main entry point (orchestrates all modules)
├── drowsiness_detector.py   # EAR, yawning, and basic head turn detection
├── head_pose.py             # Detailed head pose estimation (left/right/up/down)
├── phone_detector.py        # Phone usage detection using MediaPipe Hands
├── risk_manager.py          # Risk score calculation and trip report generation
├── utils.py                 # Helper functions (EAR, MAR, distance calculations)
├── alarm.wav                # Alarm sound file (replace with your own)
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

### Installation

1. **Open a terminal** in the `Driver_Drowsiness_Project` folder.

2. **(Optional but recommended) Create a virtual environment**:

```bash
python -m venv venv
venv\Scripts\activate   # On Windows
# or
source venv/bin/activate  # On Linux/Mac
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

The `requirements.txt` contains:
- `opencv-python` - Computer vision and video processing
- `mediapipe` - Face mesh and hand detection (deep learning models)
- `numpy` - Numerical computations
- `playsound` - Audio playback for alarms

---

### Alarm Sound (`alarm.wav`)

- The project expects an audio file named **`alarm.wav`** in the project root.
- Replace the placeholder file with a real `.wav` sound file.
- If missing, the program will still run but won't play sounds.

---

### How It Works

#### Detection Pipeline

1. **Webcam Input**  
   `main.py` opens the webcam and reads frames continuously.

2. **Face Detection**  
   `drowsiness_detector.py` uses MediaPipe Face Mesh to detect 468 facial landmarks.

3. **Eye Analysis (EAR)**  
   - Extracts 6 key points around each eye
   - Calculates Eye Aspect Ratio: `EAR = (vertical_distances) / (2 * horizontal_distance)`
   - EAR is high (~0.3+) when eyes are open, low (~0.2-) when closed

4. **Mouth Analysis (MAR)**  
   - Extracts 6 key points around the mouth
   - Calculates Mouth Aspect Ratio (similar to EAR)
   - MAR increases significantly when yawning

5. **Head Pose Estimation**  
   `head_pose.py` calculates:
   - **Yaw angle**: Horizontal rotation (left/right)
   - **Pitch angle**: Vertical rotation (up/down)
   - Based on nose position relative to eye centers

6. **Phone Detection**  
   `phone_detector.py`:
   - Detects hands using MediaPipe Hands
   - Checks if hand positions are near the face region
   - Uses proximity threshold to determine phone usage

7. **Risk Score Calculation**  
   `risk_manager.py`:
   - Updates risk score based on all detected behaviors
   - Increases risk when behaviors are detected
   - Decreases risk when driver is attentive (recovery)

8. **UI Display**  
   - Shows all statuses, values, and alerts on the video frame
   - Color-coded indicators for quick visual feedback

---

### Running the Program

1. Make sure your **webcam** is connected and not used by another application.

2. From inside `Driver_Drowsiness_Project`, run:

```bash
python main.py
```

3. You should see:

- Live webcam video with comprehensive overlays:
  - **EAR** and **MAR** values (top-left)
  - **Head pose** status (top-left)
  - **Risk score** with visual bar (top-right)
  - **Status panel** (bottom-right) showing:
    - Drowsiness status
    - Yawning status
    - Phone status
    - Head pose
    - Current risk score
- **Alert messages** when behaviors are detected:
  - "DROWSINESS DETECTED" (big red text + alarm sound)
  - "YAWNING DETECTED" (orange text)
  - "PHONE USAGE DETECTED" (red text)
  - "DISTRACTION DETECTED" (red text)

4. Press **`q`** in the video window to quit and generate the trip report.

5. Check `trip_report.txt` for detailed session statistics.

---

### Customization

All detection thresholds can be adjusted in the respective module files:

#### `drowsiness_detector.py` - `DetectionConfig`:
- `ear_threshold`: EAR threshold for closed eyes (default: 0.25)
- `mar_threshold`: MAR threshold for yawning (default: 0.6)
- `closed_eyes_time`: Seconds eyes must stay closed (default: 2.0)

#### `head_pose.py` - `HeadPoseConfig`:
- `yaw_threshold`: Degrees for left/right detection (default: 15.0°)
- `pitch_threshold`: Degrees for up/down detection (default: 15.0°)
- `distraction_time`: Seconds head must be turned (default: 2.0)

#### `phone_detector.py` - `PhoneDetectionConfig`:
- `face_hand_proximity_threshold`: Distance threshold (default: 0.15)
- `phone_detection_time`: Seconds to trigger warning (default: 1.0)

#### `risk_manager.py` - `RiskScoreConfig`:
- `drowsiness_risk_rate`: Risk increase per second when drowsy (default: 15.0)
- `yawning_risk_rate`: Risk increase per second when yawning (default: 5.0)
- `phone_usage_risk_rate`: Risk increase per second when using phone (default: 10.0)
- `distraction_risk_rate`: Risk increase per second when distracted (default: 8.0)
- `recovery_rate`: Risk decrease per second when attentive (default: 2.0)

---

### Performance Notes

- The system is designed to run in **real-time** on a normal laptop webcam.
- Uses lightweight MediaPipe models (optimized for mobile/edge devices).
- All processing happens frame-by-frame with minimal latency.
- For best performance, ensure good lighting and clear face visibility.

---

### Technical Details

- **MediaPipe Face Mesh**: 468 facial landmarks, runs at ~30 FPS
- **MediaPipe Hands**: Hand landmark detection, runs at ~30 FPS
- **EAR Formula**: Based on the paper "Real-Time Eye Blink Detection using Facial Landmarks"
- **MAR Formula**: Similar geometric approach to EAR for mouth opening
- **Head Pose**: Geometric estimation using 3D facial landmarks

---

### Important Notes

⚠️ **This is a learning/research project, not a production safety system.**

- For real-world deployment in vehicles, additional:
  - Testing and validation
  - Robustness improvements
  - Safety certifications
  - Hardware integration
  - Legal compliance

are required.

---

### Troubleshooting

**Webcam not opening:**
- Check if another application is using the camera
- Try changing camera index in `main.py`: `cv2.VideoCapture(1)` instead of `0`

**Poor detection:**
- Ensure good lighting
- Keep face clearly visible to camera
- Adjust thresholds in config classes if needed

**Alarm not playing:**
- Check if `alarm.wav` exists and is a valid audio file
- Install `playsound` library: `pip install playsound`

---

### License

This project is provided as-is for educational purposes.

---

### Credits

- Uses **MediaPipe** by Google for face and hand detection
- Uses **OpenCV** for computer vision operations
- EAR algorithm based on research papers on eye blink detection
