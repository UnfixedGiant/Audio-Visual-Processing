import os
import glob
import cv2 as cv
import numpy as np

x1, x2 = 980, 1204
y1, y2 = 841, 955

rows, cols = y2 - y1, x2 - x1

# triangle
d = 8
# square
k = 6

DATA_DIR = "video"
OUT_DIR = "video_features"


os.makedirs(OUT_DIR, exist_ok=True)


# Using mask instead
def keep_upper_triangle(src, d):
    rows, cols = src.shape
    dest = np.zeros_like(src)

    for i in range(rows):
        for j in range(cols):
            if i + j < d:
                dest[i, j] = src[i, j]

    return dest


def keep_upper_square(src, k):
    dest = np.zeros_like(src)
    dest[:k, :k] = src[:k, :k]

    return dest


# Does the same thing as the upper triangle function, just faster.
mask = np.indices((rows, cols)).sum(axis=0) < d

# Does the same as upper square just faster.

# i, j = np.indices((rows, cols))
# mask = (i < k) & (j < k)


# Video features for a single file. Used in main for testing on new data.
def single_video_features(path):
    cap = cv.VideoCapture(path)

    features = []

    while cap.isOpened():
        ret, frm = cap.read()

        if not ret:
            break

        gray = cv.cvtColor(frm, cv.COLOR_BGR2GRAY)
        roi = gray[y1:y2, x1:x2]

        roi_dct = cv.dct(np.float32(roi))
        features.append(roi_dct[mask][1:])

    cap.release()

    video_features = np.array(features).T

    return video_features


# Generate video features for all video files.
def gen_video_features():
    for path in sorted(glob.glob(f"{DATA_DIR}/*.mp4")):
        name = os.path.splitext(os.path.basename(path))[0]
        np.save(f"{OUT_DIR}/{name}.npy", single_video_features(path))
