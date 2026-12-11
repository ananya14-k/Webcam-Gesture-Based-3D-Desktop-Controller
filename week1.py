#Python standard-library path helper : Builds reliable file paths so we find models/hand_landmarker.task 
# no matter where we run the command from.
from pathlib import Path
#Real-time computer vision & image/video library
import cv2 as cv
#Google's on-device ML pipeline/tasks library
import mediapipe as mp
#Gives a short nickname to BaseOptions (used for core settings like where the model file is).
BaseOptions = mp.tasks.BaseOptions
#Gives a short nickname to the main hand-tracking detector class.
HandLandmarker = mp.tasks.vision.HandLandmarker
#Gives a short nickname to the settings box where you bundle your hand-tracking preferences.
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
#Gives a short nickname to the mode choices (single image, video/webcam, or async live stream).
VisionRunningMode = mp.tasks.vision.RunningMode
#Starts at the folder where this Python file (__file__) lives, then steps into models/hand_landmarker.task. 
model_path = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
#Starts filling out the settings form for HandLandmarker
options = HandLandmarkerOptions(
    #Converts model_path to plain text (str(...)) and hands it over so MediaPipe knows which .task model weights to load.
    base_options=BaseOptions(model_asset_path=str(model_path)),
    #Tells MediaPipe you'll be feeding video/webcam frames in order with timestamps
    running_mode=VisionRunningMode.VIDEO,
    #Tells MediaPipe to track up to 2 hands at once.
    num_hands=2,
)
#Loads the model using your options, creates landmarker, 
# and uses with so MediaPipe automatically cleans up memory/resources when you leave this block.
#Prints a confirmation message so you know the model loaded cleanly before adding the webcam loop.
with HandLandmarker.create_from_options(options) as landmarker:
    print("HandLandmarker initialized successfully from:", model_path)
