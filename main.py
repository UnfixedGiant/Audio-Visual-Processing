import time

import cv2 as cv
import numpy as np
import sounddevice as sd
import soundfile as sf
from keras.models import load_model

from Features.Feature_Extraction import audio_features
from Features.Video_Features import single_video_features
from Features.combine_features import single_combine_features

fs = 16000
seconds = 1.5  # same as the training recordings


def record_clip(video_path="test.mp4", audio_path="test.wav"):
    cam = cv.VideoCapture(0)

    for _ in range(10):
        cam.read()

    print("Say a name please ")
    r = sd.rec(int(seconds * fs), samplerate=fs, channels=1)

    start = time.time()

    frames = []

    while time.time() - start < seconds:
        ret, frame = cam.read()

        if not ret:
            break

        frames.append(frame)

        cv.imshow("Camera", frame)
        cv.waitKey(1)

    elapsed = time.time() - start
    sd.wait()

    cam.release()
    cv.destroyAllWindows()

    h, w = frames[0].shape[:2]

    out = cv.VideoWriter(
        video_path, cv.VideoWriter_fourcc(*"mp4v"), len(frames) / elapsed, (w, h)
    )
    for f in frames:
        out.write(f)
    out.release()

    sf.write(audio_path, r, fs)


model = load_model("Model/name_classification.keras")
classes = np.load("Model/classes.npy", allow_pickle=True)
max_frames = int(np.load("Model/max_frames.npy"))

record_clip()


r, fs = sf.read("test.wav", dtype="float32")
audio = audio_features(r, fs).T
video = single_video_features("test.mp4")
0

combined = single_combine_features(video, audio)[:, :max_frames]
combined = np.pad(combined, ((0, 0), (0, max_frames - combined.shape[1])))
data = combined[np.newaxis, ..., np.newaxis]

probs = model.predict(data, verbose=0)[0]
best = np.argmax(probs)
print(f"Predicted: {classes[best]} | Confidence: {probs[best]:.2f}")
