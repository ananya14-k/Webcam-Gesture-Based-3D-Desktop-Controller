from pathlib import Path
import cv2 as cv
import mediapipe as mp
import numpy as np
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
model_path = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
)
with HandLandmarker.create_from_options(options) as landmarker:
    print("HandLandmarker initialized successfully from:", model_path)
    #0 represents webcam
    capture = cv.VideoCapture(0)
    while True:
        isTrue, frame= capture.read()
        frame = cv.flip(frame, 1)
        cv.imshow('WebCam',frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    capture.release()
    cv.destroyAllWindows()


