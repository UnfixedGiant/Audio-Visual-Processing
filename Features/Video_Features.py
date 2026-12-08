import os
import glob
import numpy as np
from scipy.fft import dctn
import cv2 as cv

from Lip_Segmentation import tracked_mouth_rois, OUT_SIZE

cols, rows = OUT_SIZE

# Block size
N = 8

# "zigzag", "triangle", "square"
SHAPE = "triangle"
# "k", "d", "s"
SIZE = 4

DATA_DIR = "video"
OUT_DIR = "video_features"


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


# Video features for a single file, using the lip-tracked crops
def single_video_features(path):
    rois = tracked_mouth_rois(path)  # list of grayscale crops, one per frame
    features = [frame_features(r.astype(np.float32)) for r in rois]
    return np.array(features).T


# Generate video features for all video files.
def gen_video_features(data_dir=DATA_DIR, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    for path in sorted(glob.glob(f"{data_dir}/*.mp4")):
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            np.save(f"{out_dir}/{name}.npy", single_video_features(path))
        except ValueError as e:
            # raised when the lips are not found in any frame
            print(f"FAILED {name}: {e}")


if __name__ == "__main__":
    gen_video_features()
