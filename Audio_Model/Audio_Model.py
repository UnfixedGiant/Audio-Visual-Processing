import sys
from pathlib import Path

# searches through the whole project root to find Features directory.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from Features.Feature_Extraction import audio_features

import soundfile as sf
import sounddevice as sd

import matplotlib.pyplot as plt
import numpy as np


import glob
from pathlib import Path
import os


from keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder


from sklearn.model_selection import train_test_split
import tensorflow as tf
from keras.models import Sequential
from keras.layers import (
    Dense,
    Activation,
    Dropout,
    Flatten,
    Conv2D,
    GlobalAveragePooling2D,
    InputLayer,
    MaxPooling2D,
)
from keras.optimizers import Adam
import matplotlib.pyplot as plt

from keras.callbacks import EarlyStopping


from sklearn import metrics

import argparse

#   python Audio_Model/Audio_Model.py                        -> triangular (original)
#   python Audio_Model/Audio_Model.py --filters rectangular  -> separate rectangular model
parser = argparse.ArgumentParser()
parser.add_argument(
    "--filters", choices=["triangular", "rectangular"], default="triangular"
)
args = parser.parse_args()

if args.filters == "triangular":
    DATA_DIR = "audio_data"
    OUT_DIR = "Audio_Model"
else:
    DATA_DIR = "audio_data_rect"
    OUT_DIR = "Audio_Model/rectangular"

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Training on {args.filters} filterbank features from {DATA_DIR}/")

data = []
labels = []

padded_data = []

max_frames = 0


for mfcc_file in sorted(glob.glob(f"{DATA_DIR}/*.npy")):
    mfcc_data = np.load(mfcc_file)
    data.append(mfcc_data)

    stemFilename = Path(os.path.basename(mfcc_file)).stem
    label = stemFilename.split("_")

    labels.append(label[0])

    if mfcc_data.shape[1] > max_frames:
        max_frames = mfcc_data.shape[1]


for mfcc in data:
    padded = np.pad(mfcc, ((0, 0), (0, max_frames - mfcc.shape[1])))
    padded_data.append(padded)


# Convert to np arrays
labels = np.array(labels)
data = np.array(padded_data)


# This adds a new dimension to the array
data = data[..., np.newaxis]

print(data.shape, len(labels))

LE = LabelEncoder()


classes = [
    "aaron",
    "alex",
    "ali",
    "charlie",
    "jacek",
    "jack",
    "jade",
    "joshua",
    "harriet",
    "mason",
    "nathan",
    "nicholas",
    "sam",
    "samuel",
    "sean",
    "toby",
    "tommy",
    "xingchen",
    "ziang",
    "zihan",
]
LE = LE.fit(classes)
labels = to_categorical(LE.transform(labels))

y_ids = np.argmax(labels, axis=1)

X_train, X_tmp, y_train, y_tmp = train_test_split(
    data, labels, test_size=0.2, random_state=0, stratify=y_ids
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=0, stratify=np.argmax(y_tmp, axis=1)
)


def create_model():

    numClasses = len(classes)

    model = Sequential()
    model.add(InputLayer(input_shape=(data.shape[1:])))

    model.add(Conv2D(16, (3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Pooling slides a window and only keeps the largest value in each window.
    model.add(Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Dropout to reduce overfitting since my model was 75%-95% accuracy and was predicting everything wrong on new data.
    model.add(GlobalAveragePooling2D())
    model.add(Dense(128))
    model.add(Dropout(0.5))
    model.add(Activation("relu"))
    model.add(Dense(numClasses))
    model.add(Activation("softmax"))

    return model


model = create_model()


model.compile(
    loss="categorical_crossentropy",
    metrics=["accuracy"],
    optimizer=Adam(learning_rate=0.001),
)


model.summary()


early_stop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

num_epochs = 100
num_batch_size = 16

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    batch_size=num_batch_size,
    epochs=num_epochs,
    verbose=1,
    callbacks=[early_stop],
)


model.save(f"{OUT_DIR}/name_classification.keras")
np.save(f"{OUT_DIR}/classes.npy", LE.classes_)
np.save(f"{OUT_DIR}/max_frames.npy", max_frames)


plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"], loc="upper left")
plt.show()


plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Model Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"], loc="upper left")
plt.show()


predicted_prob = model.predict(np.expand_dims(X_test[0, :, :], axis=0), verbose=0)
predicted_id = np.argmax(predicted_prob, axis=1)
predicted_class = LE.inverse_transform(predicted_id)


predicted_probs = model.predict(X_test, verbose=0)
predicted = np.argmax(predicted_probs, axis=1)
actual = np.argmax(y_test, axis=1)
accuracy = metrics.accuracy_score(actual, predicted)
print(f"[{args.filters}] Test accuracy: {accuracy * 100:.1f}%")


confusion_matrix = metrics.confusion_matrix(
    actual, predicted, labels=range(len(LE.classes_))
)

cm_display = metrics.ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix, display_labels=LE.classes_
)

cm_display.plot(xticks_rotation=90)
plt.show()
