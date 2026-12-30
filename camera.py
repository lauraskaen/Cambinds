import os
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"  # faz o terminal parar de encher o saco. 2026 ninguem usa mais x11. 
sys.modules["sounddevice"] = None  # type:ignore

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(9)

if not cap.isOpened():
    raise SystemExit("Could not open camera")


while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = time.monotonic_ns() // 1_000_000
    result = detector.detect_for_video(image, timestamp)
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        tip = hand[8]
        height, width = frame.shape[:2]
        x = int(tip.x * width)
        y = int(tip.y * height)
        cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)
    small = cv2.resize(frame, None, fx=0.5, fy=0.5)
    cv2.imshow("Camera", small)
    if ord("q") == cv2.waitKey(1):
        break
cap.release()
cv2.destroyAllWindows()
