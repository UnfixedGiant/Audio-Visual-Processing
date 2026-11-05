import glob, os
from matplotlib import pyplot as plt
import numpy as np
import soundfile as sf
from pathlib import Path

from Feature_Extraction import features



def mfcc_gen ():
    
    os.makedirs('mfccs', exist_ok = True)
    
    stem = Path("0_nedas_0.wav").stem
    word, speaker, iteration = stem.split("_")

    for path in glob.glob('audio/*.wav'):
        r, fs = sf.read (path, dtype = 'float32')
        X = features(r, fs)
        name = Path(path).stem
    
        # Just so i dont need to change model script from lab :p
        np.save(f'mfccs/{name}.npy', X.T)
        

def eval_mfcc_gen ():
    
    os.makedirs('eval_mfccs', exist_ok = True)
    
    stem = Path("0_nedas_0.wav").stem
    word, speaker, iteration = stem.split("_")

    for path in glob.glob('eval_audio/*.wav'):
        r, fs = sf.read (path, dtype = 'float32')
        X = features(r, fs)
        name = Path(path).stem
    
        # Just so i dont need to change model script from lab :p
        np.save(f'eval_mfccs/{name}.npy', X.T)
        



