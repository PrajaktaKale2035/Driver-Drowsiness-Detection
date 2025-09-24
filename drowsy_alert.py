# drowsy_alert_complete_with_headpose.py
import os
import time
import threading
import platform
import cv2
import dlib
import numpy as np
from imutils import face_utils
from scipy.spatial import distance as dist
from collections import deque

# ----- Sound setup -----
USE_WINSOUND = (platform.system() == "Windows")
ALARM_PATH = "Loud_Alarm_Clock_Buzzer-Muk1984-493547174.wav"  # your WAV file path

if USE_WINSOUND:
    import winsound
else:
    try:
        import playsound
    except ImportError:
        playsound = None

# ----- Config -----
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 20
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FOURCC = "MJPG"
EAR_QUEUE_LEN = 5

# ----- Alarm function -----
def play_alarm():
    if USE_WINSOUND and os.path.exists(ALARM_PATH):
        winsound.PlaySound(ALARM_PATH, winsound.SND_ASYNC)
    elif playsound is not None and os.path.exists(ALARM_PATH):
        try:
            playsound.playsound(ALARM_PATH, block=False)
        except Exception:
            pass

# ----- EAR calculation -----
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ----- Head pose estimation -----
def get_head_pose(shape):
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye left corner
        (225.0, 170.0, -135.0),      # Right eye right corner
        (-150.0, -150.0, -125.0),    # Left Mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ], dtype=np.float64)

    image_points = np.array([
        shape[30],  # Nose tip
        shape[8],   # Chin
        shape[36],  # Left eye left corner
        shape[45],  # Right eye right corner
        shape[48],  # Left Mouth corner
        shape[54]   # Right mouth corner
    ], dtype=np.float64)

    focal_length = FRAME_WIDTH
    center = (FRAME_WIDTH / 2, FRAME_HEIGHT / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )
    dist_coeffs = np.zeros((4, 1))
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    nose_end_point3D = np.array([(0.0, 0.0, 1000.0)])
    nose_end_point2D, _ = cv2.projectPoints(
        nose_end_point3D, rotation_vector, translation_vector, camera_matrix, dist_coeffs
    )
    p1 = (int(image_points[0][0]), int(image_points[0][1]))
    p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
    return (p1, p2, rotation_vector, translation_vector)

# ----- Preconditions -----
if not os.path.exists(PREDICTOR_PATH):
    raise FileNotFoundError(f"Missing facial landmark model at: {PREDICTOR_PATH}")
if not os.path.exists(ALARM_PATH):
    print(f"Warning: Alarm file not found at {ALARM_PATH}. Alerts will be silent.")

# ----- Dlib models -----
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# ----- Video capture -----
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_MSMF)
if not cap.isOpened():
    raise RuntimeError("Error: Could not open webcam")
cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
time.sleep(1)

# ----- Video writer (MP4) -----
out = cv2.VideoWriter("drowsiness_output.mp4",
                      cv2.VideoWriter_fourcc(*'mp4v'),
                      20.0,
                      (FRAME_WIDTH, FRAME_HEIGHT))

cv2.namedWindow("Drowsiness Monitor", cv2.WINDOW_NORMAL)

COUNTER = 0
alarm_ready = True
ear_queue = deque(maxlen=EAR_QUEUE_LEN)

print("Webcam initialized. Starting drowsiness detection...")

try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.005)
            continue

        # Ensure 3-channel BGR
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if frame.dtype != np.uint8:
            frame = cv2.convertScaleAbs(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray, dtype=np.uint8)

        rects = detector(gray, 0)
        for rect in rects:
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)

            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)

            # EAR calculation
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0
            ear_queue.append(ear)
            avg_ear = np.mean(ear_queue)

            cv2.putText(frame, f"EAR: {avg_ear:.3f}", (rect.left(), max(0, rect.top() - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Head pose
            p1, p2, rot_vec, trans_vec = get_head_pose(shape)
            cv2.line(frame, p1, p2, (255, 0, 0), 2)
            pitch = rot_vec[0][0]
            if pitch > 0.5:
                cv2.putText(frame, "HEAD DOWN!", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # Drowsiness alert (EAR or head pitch)
            if avg_ear < EAR_THRESHOLD or pitch > 0.5:
                COUNTER += 1
                if COUNTER >= EAR_CONSEC_FRAMES:
                    # Trigger alarm once
                    if alarm_ready:
                        threading.Thread(target=play_alarm, daemon=True).start()
                        alarm_ready = False
                    # Visual alert
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                COUNTER = 0
                alarm_ready = True

            # Draw face bounding box
            x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        out.write(frame)
        cv2.imshow("Drowsiness Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass
finally:
    cap.release()
    out.release()
    cv2.destroyAllWindows()

