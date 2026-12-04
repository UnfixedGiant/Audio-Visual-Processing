import glob, os
from matplotlib import pyplot as plt
import numpy as np
import soundfile as sf
from pathlib import Path

from Features.Feature_Extraction import audio_features


def mfcc_gen():

    os.makedirs("audio_data", exist_ok=True)

    stem = Path("nedas_0.wav").stem
    word, iteration = stem.split("_")

    for path in glob.glob("audio/*.wav"):
        r, fs = sf.read(path, dtype="float32")
        X = audio_features(r, fs)
        name = Path(path).stem

        # Just so i dont need to change model script from lab :p
        np.save(f"audio_data/{name}.npy", X.T)


def eval_mfcc_gen():

    os.makedirs("eval_mfccs", exist_ok=True)

    stem = Path("nedas_0.wav").stem
    word, iteration = stem.split("_")

    for path in glob.glob("eval_audio/*.wav"):
        r, fs = sf.read(path, dtype="float32")
        X = audio_features(r, fs)
        name = Path(path).stem

        # Just so i dont need to change model script from lab :p
        np.save(f"eval_mfccs/{name}.npy", X.T)
