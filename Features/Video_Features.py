import os
import glob
import cv2 as cv
import numpy as np
from scipy.fft import dctn

x1, x2 = 980, 1204
y1, y2 = 840, 960

rows, cols = y2 - y1, x2 - x1
# Block size
N = 8

# "zigzag", "triangle", "square"
SHAPE = "zigzag"
# "k", "d", "s"
SIZE = 4

DATA_DIR = "eval_video"
OUT_DIR = "eval_video_features"

os.makedirs(OUT_DIR, exist_ok=True)


def zigzag(n=8):
    order = []
    for s in range(2 * n - 1):
        diag = [(r, s - r) for r in range(n) if 0 <= s - r < n]
        if s % 2 == 0:
            diag = diag[::-1]
        order.extend(diag)
    return order


def get_positions(shape, size, n=8):
    if shape == "zigzag":
        return zigzag(n)[:size]

    if shape == "triangle":
        return [(r, c) for r in range(n) for c in range(n) if r + c < size]

    if shape == "square":
        return [(r, c) for r in range(size) for c in range(size)]

    raise ValueError(f"Unknown shape: {shape}")


positions = get_positions(SHAPE, SIZE, N)
# Split the pairs into a row and col array.
zr = np.array([r for r, c in positions])
zc = np.array([c for r, c in positions])


def frame_features(roi):
    blocks = roi.reshape(rows // N, N, cols // N, N).swapaxes(1, 2)
    coeffs = dctn(blocks, axes=(2, 3), norm="ortho")
    kept = coeffs[:, :, zr, zc]
    # ignore first. Just the dc.
    kept = kept[:, :, 1:]
    return kept.ravel()


# Video features for a single file
def single_video_features(path):
    cap = cv.VideoCapture(path)

    features = []
    while cap.isOpened():
        ret, frm = cap.read()

        if not ret:
            break

        gray = cv.cvtColor(frm, cv.COLOR_BGR2GRAY)
        roi = gray[y1:y2, x1:x2].astype(np.float32)
        features.append(frame_features(roi))

    cap.release()
    video_features = np.array(features).T

    return video_features


# Generate video features for all video files.
def gen_video_features(crop="fixed", out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    for path in sorted(glob.glob(f"{DATA_DIR}/*.mp4")):
        name = os.path.splitext(os.path.basename(path))[0]
        np.save(f"{OUT_DIR}/{name}.npy", single_video_features(path))


if __name__ == "__main__":
    gen_video_features()
