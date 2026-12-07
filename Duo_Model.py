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


def fit_to_frames(features, max_frames):
    n = features.shape[1]
    if n < max_frames:
        features = np.pad(features, ((0, 0), (0, max_frames - n)))
    else:
        features = features[:, :max_frames]
    return features[np.newaxis, ..., np.newaxis]


def predict_file(combined_feats, w_audio=0.7, w_video=0.3):

    x_audio = fit_to_frames(combined_feats[:40], audio_max_frames)
    x_video = fit_to_frames(combined_feats[40:], video_max_frames)

    p_audio = audio_model.predict(x_audio, verbose=0)[0]
    p_video = video_model.predict(x_video, verbose=0)[0]

    p_fused = w_audio * p_audio + w_video * p_video
    p_fused /= p_fused.sum()

    idx = np.argmax(p_fused)
    return classes[idx], p_fused[idx], p_audio, p_video, p_fused


class_list = list(classes)
actual, pred_fused, pred_audio, pred_video = [], [], [], []

for path in sorted(glob.glob("eval_combined/*.npy")):
    label = Path(path).stem.split("_")[0]
    if label not in class_list:
        print(f"Skipping {path}: unknown label '{label}'")
        continue

    combined_feats = np.load(path)
    name, conf, p_a, p_v, p_f = predict_file(combined_feats)

    actual.append(class_list.index(label))
    pred_fused.append(np.argmax(p_f))
    pred_audio.append(np.argmax(p_a))
    pred_video.append(np.argmax(p_v))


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
