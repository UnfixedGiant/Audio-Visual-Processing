import os

import sounddevice as sd
import soundfile as sf
import cv2 as cv
import time

# var
fs = 16000
seconds = 1.5
name = "ziang"
n = 20


# Make directories
os.makedirs("audio", exist_ok=True)
os.makedirs("video", exist_ok=True)


cam = cv.VideoCapture(0)
assert cam.isOpened(), "Camera did not open"


# Warm up camera
for _ in range(10):
    cam.read()


for i in range(n):
    input(f"Sample {i}: press Enter, then say '{name}'...")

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

    actual_fps = len(frames) / elapsed
    h, w = frames[0].shape[:2]

    out = cv.VideoWriter(
        f"eval_video/{name}_{i}.mp4", cv.VideoWriter_fourcc(*"mp4v"), actual_fps, (w, h)
    )

    for f in frames:
        out.write(f)

    out.release()

    sf.write(f"eval_audio/{name}_{i}.wav", r, fs)
    print(f"Saved {name}_{i}: {len(frames)} frames, {actual_fps:.1f} fps")

cam.release()
cv.destroyAllWindows()
