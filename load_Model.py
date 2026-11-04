import glob
import os
from pathlib import Path

import numpy as np

from generate_mfcc_data import mfcc_gen
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout, Flatten, Conv2D, InputLayer, MaxPooling2D


# mfcc_gen()

data = []
labels = []

padded_data = []

max_frames = 0


for mfcc_file in sorted(glob.glob('eval_mfccs/*.npy')):
    mfcc_data = np.load(mfcc_file)
    data.append(mfcc_data)
    
    stemFilename = (Path(os.path.basename(mfcc_file)).stem)
    label = stemFilename.split('_')
    
    labels.append(label[0])
    
    if mfcc_data.shape[1] > max_frames:
        max_frames = mfcc_data.shape[1]
    
    

for mfcc in data:
    padded = np.pad(mfcc, ((0,0), (0, max_frames - mfcc.shape[1])) )
    padded_data.append(padded)


# Convert to np arrays
labels = np.array(labels)
data = np.array(padded_data)

# Normalize the data using absolute values
data = data / np.max(np.abs(data))

# This adds a new dimension to the array
data = data [..., np.newaxis]



classes = ['aaron', 'alex', 'ali', 'charlie', 'jacek', 'jack', 'jade', 'joshua', 'harriet', 'mason', 'nathan', 'nicholas', 'sam', 'samuel', 'sean', 'toby', 'tommy', 'xingchen', 'ziang', 'zihan']




def create_model():
    
    numClasses = len(classes)
    
    
    model = Sequential()
    model.add(InputLayer(input_shape=(40, max_frames, 1)))
    
    
    model.add(Conv2D(32, (3, 3), padding = "same", activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # Pooling slides a window and only keeps the largest value in each window.
    
    model.add(Conv2D(64, (3, 3), padding = "same", activation = "relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    
    model.add(Conv2D(128, (3, 3), padding = "same", activation = "relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    
    # Dropout to reduce overfitting since my model was 75%-95% accuracy and was predicting everything wrong on new data. 
    
    model.add(Flatten())
    model.add(Dense(128))
    model.add(Activation('relu'))
    model.add(Dropout(0.50))
    model.add(Dense(numClasses))
    model.add(Activation('softmax'))
    
    
    return model


model = create_model()


model.load_weights("name_classification.weights.h5")


predictions = model.predict(data)


for i, probs in enumerate(predictions):
    best = np.argmax(probs)
    print(f"Actual: {labels[i]} | Predicted: {classes[best]}")