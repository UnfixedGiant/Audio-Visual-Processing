import os
import glob
import cv2 as cv
import numpy as np

x1, x2 = 980, 1204
y1, y2 = 841, 955
d = 8

os.makedirs("video_features", exist_ok=True)


def keep_upper_triangle(src, d):
    rows, cols = src.shape
    dest = np.zeros_like(src)

    for i in range(rows):
        for j in range(cols):
            if i + j < d:
                dest[i, j] = src[i, j]

    return dest


rows, cols = y2 - y1, x2 - x1
mask = np.indices((rows, cols)).sum(axis=0) < d


# Generate video features for all video files.
def gen_video_features():
    for path in sorted(glob.glob("video/*.mp4")):
        name = os.path.splitext(os.path.basename(path))[0]
        np.save(f"video_features/{name}.npy", single_video_features(path))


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
