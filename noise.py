import glob
import os
from pathlib import Path

import numpy as np
import soundfile as sf


def speech_mask(audio):
    #Estimate active 20 ms blocks automatically
    blocks = audio.reshape(-1, 320)
    # Measure the typical amplitude of each block.
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    if rms.max() < 1e-5:
        raise ValueError("Silent test recording")
    # Mark blocks at least 10% as loud as the loudest block, then expand to samples.
    return np.repeat(rms >= rms.max()*0.10, 320)


def mix_noise(audio, noise, mask, target):
    # Ignore quiet parts when measuring speech power
    speechPower = np.mean(audio[mask]**2)
    noisePower = np.mean(noise**2)
    if noisePower <= 0 or speechPower <= 0:
        raise ValueError("Cannot set SNR with zero speech or noise power")
    # Convert the requested dB ratio to a noise amplitude multiplier.
    gain = np.sqrt(speechPower / (noisePower * 10**(target/10)))
    mixture = audio + gain*noise
    # Common attenuation preserves the speech/noise ratio and prevents clipping.
    headroom = max(1., np.max(np.abs(mixture))/0.99)
    mixture /= headroom
    speech = audio/headroom
    # Subtract the scaled clean speech to recover the actual added noise.
    measured = 10*np.log10(np.mean(speech[mask]**2) / np.mean((mixture-speech)**2))
    if not np.isclose(measured, target, atol=0.01):
        raise ValueError(f"SNR mismatch: {measured} versus {target}")
    return mixture, measured


def make_noisy(noise_path="fan.wav", in_dir="eval_audio", out_dir="eval_audio_noisy", snrs=(0, -5, -10, -15, -20), seed=0):
    # Writes out_dir/<snr>dB/<name>.wav for every clean wav in in_dir
    noise, _ = sf.read(noise_path, dtype="float32")
    rng = np.random.default_rng(seed)  # fixed seed so the noisy set can be recreated

    for path in glob.glob(f"{in_dir}/*.wav"):
        audio, fs = sf.read(path, dtype="float32")
        mask = speech_mask(audio)
        for snr in snrs:
            # fan.wav is longer than the clip, so take a random 1.5 s section each time
            start = rng.integers(0, len(noise) - len(audio) + 1)
            noisy, _ = mix_noise(audio, noise[start:start + len(audio)], mask, snr)
            os.makedirs(f"{out_dir}/{snr}dB", exist_ok=True)
            sf.write(f"{out_dir}/{snr}dB/{Path(path).name}", noisy, fs)


def accuracy_on_folder(model, classes, max_frames, folder, shape):
    # Extract features from every wav in folder and return the model's accuracy on them
    from Features.Feature_Extraction import audio_features

    data, labels = [], []
    for path in glob.glob(f"{folder}/*.wav"):
        audio, fs = sf.read(path, dtype="float32")
        feats = audio_features(audio, fs, shape=shape).T  # (channels, frames) like audio_data/
        feats = feats[:, :max_frames]
        data.append(np.pad(feats, ((0, 0), (0, max_frames - feats.shape[1]))))
        labels.append(Path(path).stem.split("_")[0])

    if not data:
        raise FileNotFoundError(f"No wav files found in {folder}/")

    probs = model.predict(np.array(data)[..., np.newaxis], verbose=0)
    predicted = classes[np.argmax(probs, axis=1)]
    return np.mean(predicted == np.array(labels))


def test_snr(
    models={"Triangular": ("Audio_Model", "triangular"),
            "Rectangular": ("Audio_Model/rectangular", "rectangular")},
    clean_dir="eval_audio",
    noisy_dir="eval_audio_noisy",
    snrs=(0, -5, -10, -15, -20),
    out_png="snr_accuracy.png",
):
    # Test each model on clean audio and every noise level, then plot accuracy against SNR
    import matplotlib.pyplot as plt
    from keras.models import load_model

    snrs = sorted(snrs, reverse=True)  # clean -> noisiest, left to right
    xLabels = ["Clean"] + [f"{snr} dB" for snr in snrs]
    folders = [clean_dir] + [f"{noisy_dir}/{snr}dB" for snr in snrs]

    results = {}
    for name, (model_dir, shape) in models.items():
        model_path = f"{model_dir}/name_classification.keras"
        if not os.path.exists(model_path):
            print(f"Skipping {name}: {model_path} not found (train it first)")
            continue
        model = load_model(model_path)
        classes = np.load(f"{model_dir}/classes.npy", allow_pickle=True)
        max_frames = int(np.load(f"{model_dir}/max_frames.npy"))

        results[name] = [accuracy_on_folder(model, classes, max_frames, f, shape) * 100 for f in folders]
        for label, acc in zip(xLabels, results[name]):
            print(f"{name:12s} {label:6s} {acc:.1f}%")

    if not results:
        raise FileNotFoundError("No trained models found to test")

    plt.figure()
    for name, accs in results.items():
        plt.plot(xLabels, accs, marker="o", label=name)
    plt.xlabel("Signal-to-noise ratio")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.title("Accuracy vs fan noise level")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.show()
    return results


if __name__ == "__main__":
    import sys

    # python noise.py [noise_path] [in_dir] [out_dir]   (defaults: fan.wav eval_audio eval_audio_noisy)
    make_noisy(*sys.argv[1:4])
    test_snr(clean_dir=sys.argv[2] if len(sys.argv) > 2 else "eval_audio",
             noisy_dir=sys.argv[3] if len(sys.argv) > 3 else "eval_audio_noisy")
