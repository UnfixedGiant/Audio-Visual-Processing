import cv2 as cv
import numpy as np
from skimage import measure, morphology



SCALE = 0.2  # frames are searched at 1/5 size
TOP_PERCENT = 2  # reddest 2% of pixels are lip candidates
MIN_AREA = 15  # smallest blob kept (pixels at SCALE)
MIN_ASPECT = 1.3  # lips must be at least this much wider than tall
STRONG = 0.2  # "strong" candidates score at least this fraction of the best
OUTLIER = 1.0  # frames this many mouth widths from the clip's usual position are rejected
OPEN = 1  # opening radius: removes specks
CLOSE = 1  # closing radius: fills gaps (larger joins the nose to the lips)
YELLOW = 20  # b* above this is the orange hoodie, so it is never mistaken for the lips
SMOOTH = 9  # frames in the position average (follows the head, not the jaw)

# Crop around the lips, relative to the clip's mouth width
CROP_W = 1.6
CROP_H = 0.8
OUT_SIZE = (224, 114)  # (width, height) of each mouth crop in pixels


def redness(frame):
    # Smoothed Lab a* at SCALE, with yellow/orange pixels pushed to the minimum.
    # Excluded: pixels more yellow than red (b* > a*), which in daylight is most of the face
    # but not the pinker lips, and very yellow pixels (b* > YELLOW) plus a few pixels around
    # them, which covers the orange hoodie and the blended edges of its pattern.
    # (A fixed b* > 0 cut-off worked in the first session but removed the whole face,
    # lips included, in the daylight eval session.)
    small = cv.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)
    lab = cv.cvtColor(small, cv.COLOR_BGR2LAB).astype(np.float32)
    a = lab[:, :, 1] - 128
    b = lab[:, :, 2] - 128

    a = cv.GaussianBlur(a, (5, 5), 0)
    very_yellow = cv.dilate(np.uint8(b > YELLOW), np.ones((7, 7), np.uint8)) > 0
    yellow = (b > a) | very_yellow
    a[yellow] = a.min()
    return a, ~yellow


def lip_mask(a, valid):
    # Threshold the reddest pixels, then clean up with opening and closing
    mask = a > np.percentile(a[valid], 100 - TOP_PERCENT)
    mask = morphology.opening(mask, morphology.disk(OPEN))
    mask = morphology.closing(mask, morphology.disk(CLOSE))
    return mask


def find_lips(frame):
    # Returns the lip landmarks in full-size pixels, or None if nothing lip-like was found
    a, valid = redness(frame)

    mask = lip_mask(a, valid) & valid
    regions = measure.regionprops(measure.label(mask), intensity_image=a)

    candidates = []
    for p in regions:
        y0, x0, y1, x1 = p.bbox
        if p.area >= MIN_AREA and (x1 - x0) >= MIN_ASPECT * (y1 - y0):
            candidates.append(p)
    if not candidates:
        return None

    # Reflections in the glasses can be as red as the lips, but they are always higher up.
    # Of the strong candidates (big and red), take the lowest one.
    score = lambda p: p.area * p.intensity_mean
    best = max(score(p) for p in candidates)
    strong = [p for p in candidates if score(p) >= STRONG * best]
    lips = max(strong, key=lambda p: p.centroid[0])

    # Landmarks from the region's pixels: left/right corners, top/bottom points
    ys, xs = lips.coords[:, 0], lips.coords[:, 1]
    left = np.array([xs.min(), ys[xs == xs.min()].mean()])
    right = np.array([xs.max(), ys[xs == xs.max()].mean()])
    top = np.array([xs[ys == ys.min()].mean(), ys.min()])
    bottom = np.array([xs[ys == ys.max()].mean(), ys.max()])
    centre = np.array(lips.centroid[::-1])  # (row, col) -> (x, y)

    return {
        "left": left / SCALE,
        "right": right / SCALE,
        "top": top / SCALE,
        "bottom": bottom / SCALE,
        "centre": centre / SCALE,
        "width": (xs.max() - xs.min() + 1) / SCALE,
        "height": (ys.max() - ys.min() + 1) / SCALE,
        "area": lips.area / SCALE**2,
    }


def smooth(x, n=SMOOTH):
    # Moving average, padded at the ends so the length stays the same
    pad = n // 2
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(n) / n, mode="valid")


def fill_missing(values):
    # Fills in the gaps by averaging the locations from frame data on both sides.
    values = np.array(values, dtype=float)
    good = ~np.isnan(values[:, 0])
    if not good.any():
        raise ValueError("Lips not found in any frame")
    idx = np.arange(len(values))
    for c in range(values.shape[1]):
        values[:, c] = np.interp(idx, idx[good], values[good, c])
    return values


def track_lips(frames):
    # Per-frame lip measurements: columns are centre x, centre y, width, height, area.
    # Also returns how many frames the lips were actually found in.
    # Each frame is searched on its own, so one bad frame can't drag the following ones off.
    rows = []
    for frm in frames:
        lips = find_lips(frm)
        if lips is None:
            rows.append([np.nan] * 5)
        else:
            rows.append([*lips["centre"], lips["width"], lips["height"], lips["area"]])
    rows = np.array(rows, dtype=float)

    # Reject frames far from where the lips are for most of the clip 
    # The reference is the frame whose position the most other frames agree with,
    # rather than the median, which can land between two groups of picks.
    found_rows = ~np.isnan(rows[:, 0])
    if found_rows.any():
        pos = rows[found_rows, :2]
        radius = OUTLIER * np.median(rows[found_rows, 2])
        dists = np.hypot(*(pos[:, None, :] - pos[None, :, :]).transpose(2, 0, 1))
        ref = pos[np.argmax((dists < radius).sum(axis=1))]
        dist = np.hypot(rows[:, 0] - ref[0], rows[:, 1] - ref[1])
        rows[dist > radius] = np.nan
    found = int(np.sum(~np.isnan(rows[:, 0])))

    track = fill_missing(rows)
    track[:, 0] = smooth(track[:, 0])
    track[:, 1] = smooth(track[:, 1])
    return track, found


def read_frames(path):
    cap = cv.VideoCapture(path)
    frames = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        frames.append(frm)
    cap.release()
    return frames


def crop(gray, cx, cy, w, h):
    # Crop a box centred on (cx, cy) that may go past the frame edge (edge pixels repeated)
    x1, y1 = int(cx - w / 2), int(cy - h / 2)
    x2, y2 = x1 + int(w), y1 + int(h)
    H, W = gray.shape
    pad = max(0, -x1, -y1, x2 - W, y2 - H)
    if pad:
        gray = cv.copyMakeBorder(gray, pad, pad, pad, pad, cv.BORDER_REPLICATE)
    roi = gray[y1 + pad : y2 + pad, x1 + pad : x2 + pad]
    return cv.resize(roi, OUT_SIZE, interpolation=cv.INTER_AREA)


def tracked_mouth_rois(path):
    # Greyscale mouth crops (OUT_SIZE) that follow the lips, one per frame
    frames = read_frames(path)
    track, _ = track_lips(frames)

    # One crop size per clip (median lip width), so the mouth widening while
    # speaking still shows in the crop instead of being scaled away
    width = np.median(track[:, 2])
    return [
        crop(cv.cvtColor(f, cv.COLOR_BGR2GRAY), cx, cy, CROP_W * width, CROP_H * width)
        for f, (cx, cy) in zip(frames, track[:, :2])
    ]


def lip_shape_features(path):
    # Shape features per frame (4 x frames): width, height, area, height/width.
    # Divided by the clip's median width so they don't depend on distance from the camera.
    track, _ = track_lips(read_frames(path))
    scale = np.median(track[:, 2])
    width = track[:, 2] / scale
    height = track[:, 3] / scale
    area = track[:, 4] / scale**2
    return np.array([width, height, area, height / width])
