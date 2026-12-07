import os
import glob
import numpy as np
from pathlib import Path

AUD_DATA_DIR = "eval_audio_data"
VID_DATA_DIR = "eval_video_features"
OUT_DIR = "eval_combined"


def multiple_combine_features():
    os.makedirs(OUT_DIR, exist_ok=True)

    for mfcc_path in sorted(glob.glob(f"{AUD_DATA_DIR}/*.npy")):
        name = Path(mfcc_path).stem

        video_path = f"{VID_DATA_DIR}/{name}.npy"

        audio = np.load(mfcc_path)
        video = np.load(video_path)

        T = audio.shape[1]
        cols = np.linspace(0, video.shape[1] - 1, T).astype(int)
        video = video[:, cols]

        # make the video values a similar size to the audio values
        video = video - video.mean(axis=1, keepdims=True)
        video = video / video.std()

        combined = np.concatenate([audio, video], axis=0)
        np.save(f"{OUT_DIR}/{name}.npy", combined)


def single_combine_features(video_features, audio_features):
    T = audio_features.shape[1]
    cols = np.linspace(0, video_features.shape[1] - 1, T).astype(int)
    video_features = video_features[:, cols]

    video_features = video_features - video_features.mean(axis=1, keepdims=True)
    video_features = video_features / video_features.std()

    combined = np.concatenate([audio_features, video_features], axis=0)

    return combined


if __name__ == "__main__":
    multiple_combine_features()
