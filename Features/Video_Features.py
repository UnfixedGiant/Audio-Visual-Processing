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

# Which features single_video_features returns:
#   "flow": up/down movement of the mouth between frames (optical flow)
#   "dct":  8x8 block DCT of each mouth crop
FEATURE = "flow"

FLOW_SIZE = (128, 64)  # (width, height) the mouth crop is shrunk to before measuring movement
FLOW_BINS = 16  # values per frame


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


def frame_flow(prev, curr):
    # Optical flow (Farneback) between two frames: how far each pixel moved, as (dx, dy)
    flow = cv.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 11, 3, 5, 1.1, 0)
    # Up/down movement (dy) of each row, averaged across the middle half of the mouth
    width = prev.shape[1]
    return flow[:, width // 4 : 3 * width // 4, 1].mean(axis=1)


def flow_features(rois):
    rois = [cv.resize(r, FLOW_SIZE, interpolation=cv.INTER_AREA) for r in rois]

    # Nothing to compare the first frame with, so it gets zero movement.
    # This keeps one column per frame, the same as the DCT features.
    rows = [np.zeros(FLOW_SIZE[1], np.float32)]
    rows += [frame_flow(a, b) for a, b in zip(rois[:-1], rois[1:])]
    v = np.array(rows)  # (frames, 64 rows)

    # Subtract the movement shared by the whole crop (head moving, tracking jitter),
    # keeping how the lips and jaw move relative to each other
    v -= v.mean(axis=1, keepdims=True)

    # 64 rows -> FLOW_BINS values per frame (each value averages 4 neighbouring rows)
    v = cv.resize(v, (FLOW_BINS, len(v)), interpolation=cv.INTER_AREA)

    # Standardise each value over the clip, so every clip has the same scale
    v = (v - v.mean(axis=0)) / (v.std(axis=0) + 1e-6)
    return v.T  # (FLOW_BINS, frames), like the other feature files


# Video features for a single file, using the lip-tracked crops
def single_video_features(path):
    rois = tracked_mouth_rois(path)  # list of grayscale crops, one per frame

    if FEATURE == "flow":
        return flow_features(rois)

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
