import glob
import os
from pathlib import Path

from keras.models import load_model
import numpy as np
import random

from generate_mfcc_data import eval_mfcc_gen



eval_mfcc_gen()

data = []
labels = []
padded_data = []


model = load_model('name_classification.keras')
classes = np.load('classes.npy', allow_pickle=True)
max_frames = int(np.load('max_frames.npy'))


files = glob.glob('eval_mfccs/*.npy')
files = random.sample(files, k=min(10, len(files)))

for mfcc_file in files:
    mfcc_data = np.load(mfcc_file)
    data.append(mfcc_data)
    
    stemFilename = (Path(os.path.basename(mfcc_file)).stem)
    label = stemFilename.split('_')
    
    labels.append(label[0])
    

for mfcc in data:
    padded = np.pad(mfcc, ((0,0), (0, max_frames - mfcc.shape[1])) )
    padded_data.append(padded)


# Convert to np arrays
labels = np.array(labels)
data = np.array(padded_data)

# This adds a new dimension to the array
data = data [..., np.newaxis]


predictions = model.predict(data)


# Print results
for i, probs in enumerate(predictions):
    best = np.argmax(probs)
    print(f"Actual: {labels[i]} | Predicted: {classes[best]}")