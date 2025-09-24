# 🚗 Drowsiness Detection & Alert System with Head Pose Monitoring

This project implements a **real-time driver drowsiness detection system** using **Eye Aspect Ratio (EAR)** and **head pose estimation**.  
It monitors the driver’s face via webcam and triggers **audio & visual alerts** when signs of drowsiness are detected.  

---

## 🎯 Features
- Detects eye closure using **EAR**.  
- Monitors head pose to detect **head drooping**.  
- Combines **EAR + head pitch** for accurate drowsiness detection.  
- Plays **alarm sound** for drowsiness alerts.  
- Records video output (`drowsiness_output.mp4`) for review.  

---

## 🛠 Technology Stack
| Component       | Purpose |
|----------------|---------|
| Python 3.x     | Programming language |
| OpenCV         | Video capture, image processing, visualization |
| Dlib           | Face detection & landmark extraction |
| Imutils        | Facial landmark helper |
| SciPy          | Euclidean distance calculations |
| Numpy          | Array operations |
| Threading      | Asynchronous alarm playback |
| Winsound / Playsound | Cross-platform audio alerts |

---

## ⚙️ Installation
1. Clone the repository or copy the script.
2. Install required libraries:
```bash
pip install opencv-python dlib imutils numpy scipy playsound
Download required files:

shape_predictor_68_face_landmarks.dat (Dlib facial landmark model)

Loud_Alarm_Clock_Buzzer-Muk1984-493547174.wav (alarm sound)

🔍 How It Works
Face Detection: Detects faces using Dlib's frontal face detector.

Eye Aspect Ratio (EAR): Monitors eye closure; alerts if below threshold.

Head Pose Estimation: Tracks head pitch; alerts if head tilts downward.

Alert System:

Visual: Red text alerts ("DROWSINESS ALERT!", "HEAD DOWN!")

Audio: Alarm sound using system speaker asynchronously

Video Recording: Saves the monitoring session as drowsiness_output.mp4.

⚙️ Configuration
Parameter	Description	Default
EAR_THRESHOLD	Minimum EAR to detect drowsiness	0.25
EAR_CONSEC_FRAMES	Frames below threshold to trigger alert	20
CAM_INDEX	Webcam device index	0
FRAME_WIDTH	Width of video frames	640
FRAME_HEIGHT	Height of video frames	480
ALARM_PATH	Path to alarm sound file	"Loud_Alarm_Clock_Buzzer-Muk1984-493547174.wav"

▶️ Usage
bash
Copy code
python drowsy_alert_complete_with_headpose.py
The webcam window displays:

🟢 Green contours → Eyes

🔵 Blue line → Nose direction (head pose)

🔴 Red text → Alerts for drowsiness/head down

Press q to quit.

💡 Notes
Works best in well-lit environments.

Adjust EAR_THRESHOLD and EAR_CONSEC_FRAMES to suit the individual.

Ensure the alarm sound path is correct for audio alerts.


