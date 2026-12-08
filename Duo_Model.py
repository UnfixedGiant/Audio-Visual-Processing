from matplotlib import pyplot as plt
import numpy as np
from keras.models import load_model

import glob
from pathlib import Path

from sklearn import metrics

####################################################
####################################################

video_model = load_model("Video_Model/name_classification.keras")
video_classes = np.load("Video_Model/classes.npy", allow_pickle=True)
video_max_frames = int(np.load("Video_Model/max_frames.npy"))

audio_model = load_model("Audio_Model/name_classification.keras")
audio_classes = np.load("Audio_Model/classes.npy", allow_pickle=True)
audio_max_frames = int(np.load("Audio_Model/max_frames.npy"))


classes = video_classes


NOISY_AUDIO_DIR = "eval_noisy_data"  # noisy audio features
VIDEO_DIR = "eval_video_features"  # raw video features


def fit_to_frames(features, max_frames):
    n = features.shape[1]
    if n < max_frames:
        features = np.pad(features, ((0, 0), (0, max_frames - n)))
    else:
        features = features[:, :max_frames]
    return features[np.newaxis, ..., np.newaxis]


def normalise_video(v):
    v = v - v.mean(axis=1, keepdims=True)
    return v / v.std()


def predict_file(audio_feats, video_feats, w_audio=0.7, w_video=0.3):

    x_audio = fit_to_frames(audio_feats, audio_max_frames)
    x_video = fit_to_frames(normalise_video(video_feats), video_max_frames)

    p_audio = audio_model.predict(x_audio, verbose=0)[0]
    p_video = video_model.predict(x_video, verbose=0)[0]

    p_fused = w_audio * p_audio + w_video * p_video
    p_fused /= p_fused.sum()

    idx = np.argmax(p_fused)
    return classes[idx], p_fused[idx], p_audio, p_video, p_fused


class_list = list(classes)
actual, pred_fused, pred_audio, pred_video = [], [], [], []


for audio_path in sorted(glob.glob(f"{NOISY_AUDIO_DIR}/*.npy")):

    stem = Path(audio_path).stem
    label = stem.split("_")[0]
    if label not in class_list:
        print(f"Skipping {audio_path}: unknown label '{label}'")
        continue

    video_path = f"{VIDEO_DIR}/{stem}.npy"
    if not Path(video_path).exists():
        print(f"Skipping {audio_path}: no video features at {video_path}")
        continue

    audio_feats = np.load(audio_path)
    video_feats = np.load(video_path)
    name, conf, p_a, p_v, p_f = predict_file(audio_feats, video_feats)

    actual.append(class_list.index(label))
    pred_fused.append(np.argmax(p_f))
    pred_audio.append(np.argmax(p_a))
    pred_video.append(np.argmax(p_v))


print(f"Files evaluated: {len(actual)}")
print(f"Audio only: {metrics.accuracy_score(actual, pred_audio) * 100:.1f}%")
print(f"Video only: {metrics.accuracy_score(actual, pred_video) * 100:.1f}%")


accuracy = metrics.accuracy_score(actual, pred_fused)
print(f"Fused Model Accuracy: {accuracy * 100:.1f}%")

confusion_matrix = metrics.confusion_matrix(
    actual, pred_fused, labels=range(len(class_list))
)
cm_display = metrics.ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix, display_labels=class_list
)
cm_display.plot(xticks_rotation=90)
plt.show()
