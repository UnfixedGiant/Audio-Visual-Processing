import glob
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
from sklearn import metrics
from keras.models import load_model

MODEL_DIR = "Video_Model"
FEATURE_DIR = "eval_video_features"

model = load_model(f"{MODEL_DIR}/name_classification.keras")
classes = np.load(f"{MODEL_DIR}/classes.npy", allow_pickle=True)
max_frames = int(np.load(f"{MODEL_DIR}/max_frames.npy"))

class_list = list(classes)


def normalise_video(v):
    v = v - v.mean(axis=1, keepdims=True)
    return v / v.std()


def fit_to_frames(features, max_frames):
    n = features.shape[1]
    if n < max_frames:
        features = np.pad(features, ((0, 0), (0, max_frames - n)))
    else:
        features = features[:, :max_frames]
    return features


data, actual = [], []

for path in sorted(glob.glob(f"{FEATURE_DIR}/*.npy")):
    stem = Path(path).stem

    label = stem.split("_")[0]

    if label not in class_list:
        print(f"Skipping {path}: unknown label '{label}'")
        continue

    feats = normalise_video(np.load(path))
    data.append(fit_to_frames(feats, max_frames))
    actual.append(class_list.index(label))

X_test = np.array(data)[..., np.newaxis]
print(X_test.shape)


predicted = np.argmax(model.predict(X_test, verbose=0), axis=1)


accuracy = metrics.accuracy_score(actual, predicted)
print(f"Files evaluated: {len(actual)}")
print(f"Accuracy: {accuracy * 100:.1f}%")


cm = metrics.confusion_matrix(actual, predicted, labels=range(len(class_list)))
disp = metrics.ConfusionMatrixDisplay(cm, display_labels=class_list)
disp.plot(xticks_rotation=90)
plt.tight_layout()
plt.show()
