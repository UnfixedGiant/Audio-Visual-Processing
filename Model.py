from Feature_Extraction import features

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
from keras.layers import Dense, Activation, Dropout, Flatten, Conv2D, InputLayer, MaxPooling2D
from keras.optimizers import Adam
import matplotlib.pyplot as plt


from sklearn import metrics

data = []
labels = []

padded_data = []

max_frames = 0


for mfcc_file in sorted(glob.glob('mfccs/*.npy')):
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


LE=LabelEncoder()


classes = ['aaron', 'alex', 'ali', 'charlie', 'jacek', 'jack', 'jade', 'joshua', 'harriet', 'mason', 'nathan', 'nicholas', 'sam', 'samuel', 'sean', 'toby', 'tommy', 'xingchen', 'ziang', 'zihan']
LE = LE.fit(classes)
labels=to_categorical(LE.transform(labels))


X_train, X_tmp, y_train, y_tmp = train_test_split(data,
labels, test_size=0.3, random_state=0)


X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp,
test_size=0.5, random_state=0)


def create_model():
    
    numClasses = len(classes)
    
    
    model = Sequential()
    model.add(InputLayer(input_shape=(40, max_frames, 1)))
    
    
    model.add(Conv2D(32, (3, 3), padding = "same", activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    
    model.add(Conv2D(64, (3, 3), padding = "same", activation = "relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    
    model.add(Conv2D(128, (3, 3), padding = "same", activation = "relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    
    
    model.add(Flatten())
    model.add(Dense(128))
    model.add(Activation('relu'))
    model.add(Dropout(0.50))
    model.add(Dense(numClasses))
    model.add(Activation('softmax'))
    
    
    return model


model = create_model()


model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer=Adam(learning_rate=0.001))


model.summary()


num_epochs = 25
num_batch_size = 32

history = model.fit(X_train, y_train, validation_data=(X_val, y_val), batch_size=num_batch_size, epochs=num_epochs, verbose=1)


model.save_weights('name_classification.weights.h5')


plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.show()


plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')
plt.show()


predicted_prob = model.predict(np.expand_dims(X_test[0,:,:], axis = 0), verbose=0)
predicted_id = np.argmax(predicted_prob,axis=1)
predicted_class = LE.inverse_transform(predicted_id)


predicted_probs=model.predict(X_test,verbose=0)
predicted=np.argmax(predicted_probs,axis=1)
actual=np.argmax(y_test,axis=1)
accuracy = metrics.accuracy_score(actual, predicted)
print(f'Accuracy: {accuracy * 100}%')




confusion_matrix = metrics.confusion_matrix(
np.argmax(y_test,axis=1), predicted)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix)

cm_display.plot()
plt.show()