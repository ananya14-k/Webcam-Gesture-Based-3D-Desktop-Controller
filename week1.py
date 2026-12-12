from pathlib import Path
import cv2 as cv
import mediapipe as mp
import numpy as np
import time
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
    #record loop start time for timestamp accuracy
    start=time.perf_counter()
    # track previous timestamp to check strictly larger next val
    last=-1
    mp_hands=mp.tasks.vision.HandLandmarksConnections
    mp_drawing=mp.tasks.vision.drawing_utils
    mp_drawing_styles=mp.tasks.vision.drawing_styles
    landmark_style=mp_drawing_styles.get_default_hand_landmarks_style()
    connection=mp_drawing_styles.get_default_hand_connections_style()

    while True:
        isTrue, frame= capture.read()
        if not isTrue:
            break
        frame = cv.flip(frame, 1)

        elapsed_time=int((time.perf_counter()-start)*1000)
        timestamp=max(elapsed_time,last+1)
        #fps calc
        fps=1000.0/(timestamp-last)
        last=timestamp
        #display fps
        cv.putText(frame, str(int(fps))+" FPS", (10, 70), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)


        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = landmarker.detect_for_video(mp_image, timestamp)

        height,width,_=frame.shape
        #list of hands, each hand has 21 (cx cy) tuples
        all_hand_pixels=[] 
        for hand_landmarks in detection_result.hand_landmarks:
            hand_pixels=[]
            for l in hand_landmarks:
                cx=int(l.x*width)
                cy=int(l.y*height)
                hand_pixels.append((cx,cy))
            all_hand_pixels.append(hand_pixels)
        # for hand_landmarks in detection_result.hand_landmarks:
            mp_drawing.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS,landmark_style,connection,)
        cv.imshow('WebCam',frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    capture.release()
    cv.destroyAllWindows()


