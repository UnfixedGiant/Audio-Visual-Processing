import glob
import os
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
from sklearn import metrics

from generate_mfcc_data import eval_mfcc_gen
from keras.models import Sequential, load_model

from keras.utils import to_categorical


eval_mfcc_gen()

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

# This adds a new dimension to the array
data = data [..., np.newaxis]


model = load_model('name_classification.keras')
classes = np.load('classes.npy', allow_pickle=True)
max_frames = int(np.load('max_frames.npy'))


predictions = model.predict(data)


for i, probs in enumerate(predictions):
    best = np.argmax(probs)
    print(f"Actual: {labels[i]} | Predicted: {classes[best]}")
    
    
    
X_test = data                                     

class_list = [str(c) for c in classes]               
y_test = to_categorical([class_list.index(str(l)) for l in labels],num_classes=len(class_list))

predicted_probs = model.predict(X_test, verbose=0)
predicted = np.argmax(predicted_probs, axis=1)
actual = np.argmax(y_test, axis=1)

accuracy = metrics.accuracy_score(actual, predicted)
print(f'Accuracy: {accuracy * 100:.1f}%')

confusion_matrix = metrics.confusion_matrix(actual, predicted, labels=range(len(class_list)))
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=confusion_matrix, display_labels=class_list)
cm_display.plot(xticks_rotation=90)
plt.show()