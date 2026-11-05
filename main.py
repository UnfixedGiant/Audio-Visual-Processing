import time

import numpy as np
import sounddevice as sd
import soundfile as sf
from keras.models import load_model

from Feature_Extraction import features


model = load_model('name_classification.keras')
classes = np.load('classes.npy', allow_pickle=True)
max_frames = int(np.load('max_frames.npy'))


fs = 16000
seconds = 1


time.sleep(1.0)

print("Say a name please ")
r = sd.rec(seconds * fs, samplerate=fs, channels = 1)

sd.wait()

sf.write('nedas.wav', r, fs)

r = r[:, 0]

data = features(r, fs).T
data = np.pad(data, ((0,0), (0, max_frames - data.shape[1])) )

data = data[np.newaxis, ..., np.newaxis]

probs = model.predict(data)[0]
best = np.argmax(probs)
print(f"Actual: {classes[best]} | Predicted: {probs[best]}")