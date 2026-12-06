import glob
import os
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
from sklearn import metrics

from keras.models import Sequential, load_model

from keras.utils import to_categorical


from Features.combine_features import single_combine_features

data = []
labels = []

padded_data = []

max_frames = 0


model = load_model("Model/name_classification.keras")
classes = np.load("Model/classes.npy", allow_pickle=True)
max_frames = int(np.load("Model/max_frames.npy"))


for path in sorted(glob.glob("eval_combined/*.npy")):
    name = Path(path).stem

    combined = np.load(path)
    combined = combined[:, :max_frames]
    combined = np.pad(combined, ((0, 0), (0, max_frames - combined.shape[1])))

    data.append(combined)
    labels.append(name.split("_")[0])


data = np.array(data)

# This adds a new dimension to the array
data = data[..., np.newaxis]

predictions = model.predict(data)


X_test = data

class_list = [str(c) for c in classes]
y_test = to_categorical(
    [class_list.index(str(l)) for l in labels], num_classes=len(class_list)
)

predicted_probs = model.predict(X_test, verbose=0)
predicted = np.argmax(predicted_probs, axis=1)
actual = np.argmax(y_test, axis=1)

accuracy = metrics.accuracy_score(actual, predicted)
print(f"Accuracy: {accuracy * 100:.1f}%")

confusion_matrix = metrics.confusion_matrix(
    actual, predicted, labels=range(len(class_list))
)

cm_display = metrics.ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix, display_labels=class_list
)

cm_display.plot(xticks_rotation=90)
plt.show()
