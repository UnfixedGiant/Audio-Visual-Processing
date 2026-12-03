import os
import glob
import numpy as np
from pathlib import Path


def multiple_combine_features():
    os.makedirs("combined", exist_ok=True)

    for mfcc_path in sorted(glob.glob("mfccs/*.npy")):
        name = Path(mfcc_path).stem

        video_path = f"video_features/{name}.npy"

        audio = np.load(mfcc_path)
        video = np.load(video_path)

        T = audio.shape[1]
        cols = np.linspace(0, video.shape[1] - 1, T).astype(int)
        video = video[:, cols]

        # make the video values a similar size to the audio values
        video = video - video.mean(axis=1, keepdims=True)
        video = video / video.std()

        combined = np.concatenate([audio, video], axis=0)
        np.save(f"combined/{name}.npy", combined)


def single_combine_features(video_features, audio_features):
    T = audio_features.shape[1]
    cols = np.linspace(0, video_features.shape[1] - 1, T).astype(int)
    video_features = video_features[:, cols]

    video_features = video_features - video_features.mean(axis=1, keepdims=True)
    video_features = video_features / video_features.std()

    combined = np.concatenate([audio_features, video_features], axis=0)

    return combined
