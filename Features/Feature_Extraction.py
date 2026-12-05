import soundfile as sf
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.fftpack import dct

import numpy as np

# r_in, fs_in = sf.read('audio/speech.wav', dtype = 'float32')

# https://www.geeksforgeeks.org/nlp/mel-frequency-cepstral-coefficients-mfcc-for-speech-recognition/


# Split the signal into overalapping frames.
def audioSignal(r_in, fs_in, frame_size, frame_stride):

    # This helps to balance out the spectrum by amplifying higher frequencies
    pre_emphasis = 0.97
    r_in_preemphasis = np.append(r_in[0], r_in[1:] - pre_emphasis * r_in[:-1])

    frame_length, frame_step = int(round(frame_size * fs_in)), int(
        round(frame_stride * fs_in)
    )
    signal_length = len(r_in_preemphasis)

    num_frames = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step))

    # Pad signal so that all frames have the same number of samples.
    pad_signal = num_frames * frame_step + frame_length
    z = np.zeros((pad_signal - signal_length))
    pad_signal = np.append(r_in_preemphasis, z)

    # Tile repeats an array.
    indices = (
        np.tile(np.arange(0, frame_length), (num_frames, 1))
        + np.tile(
            np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)
        ).T
    )
    frames = pad_signal[indices.astype(np.int32, copy=False)]

    return frames


##########################################


##########################################################################################################################################################################
##########################################################################################################################################################################


# Mag and phase


def magAndPhase(speechFrames, fs, nfft):

    # Hamming on the speech Frame
    window = np.hamming(speechFrames.shape[-1])
    windowFrames = speechFrames * window

    # Compute DFT and pads the frame if its shorter ""
    spectrum = np.fft.rfft(windowFrames, n=nfft)

    freq = np.fft.rfftfreq(nfft, d=1 / fs)

    # Compute magnitude spectra
    magSpec = np.abs(spectrum)
    # Compute phase spectra
    phaseSpec = np.angle(spectrum)

    return magSpec, phaseSpec, freq


##########################################################


# Plotting the Mag and Phase in a subplot.

# fig, axs = plt.subplots(2, 1)
# fig.suptitle("Magnitude and Phase Spectra")
# axs[0].plot(freq, magSpec[5])
# axs[1].plot(freq, phaseSpec[5])

# plt.show()


##########################################################################################################################################################################
##########################################################################################################################################################################


# Hz to Mel
def hzToMel(freq):
    return 1125 * np.log(1 + freq / 700)


# Mel to Hz
def melToHz(mel):
    return 700 * (np.exp(mel / 1125) - 1)


# Mel filterbank. Triangular


def genFilterbank(channels, fs, nfft, shape="triangular"):

    minFreq = 0
    maxFreq = fs / 2

    melMinFreq = hzToMel(minFreq)
    melMaxFreq = hzToMel(maxFreq)

    melPoints = np.linspace(melMinFreq, melMaxFreq, channels + 2)

    # Convert to Hz
    hzPoints = melToHz(melPoints)

    # Map the Hz to points as int's
    binPoints = np.floor((nfft + 1) * hzPoints / fs).astype(int)
    fbank = np.zeros((channels, int(np.floor(nfft / 2 + 1))))

    for m in range(1, channels + 1):
        fMMinus = binPoints[m - 1]  # Left
        fM = binPoints[m]  # Middle
        fMPlus = binPoints[m + 1]  # Right

        if shape == "rectangular":
            # Same mel-spaced centres as the triangles, adjacent bands don't overlap.
            lo = (fMMinus + fM) // 2
            hi = max((fM + fMPlus) // 2, lo + 1)  # at least one bin wide
            fbank[m - 1, lo:hi] = 1.0
            continue

        # Left to middle
        for k in range(fMMinus, fM):
            fbank[m - 1, k] = (k - binPoints[m - 1]) / (binPoints[m] - binPoints[m - 1])
        # Middle to right
        for k in range(fM, fMPlus):
            fbank[m - 1, k] = (binPoints[m + 1] - k) / (binPoints[m + 1] - binPoints[m])

    return fbank


#####################################


def audio_features(
    signal, fs, nfft=512, channels=40, numCeps=12, cepLifter=22, shape="triangular"
):

    frames = audioSignal(signal, fs, 0.025, 0.0125)

    magSpec, phaseSpec, freq = magAndPhase(frames, fs, nfft)
    fbank = genFilterbank(channels, fs, nfft, shape)

    # Get the power spectrum
    powSpec = (magSpec**2) / nfft

    # Apply filterbank
    filterEnergies = np.dot(powSpec, fbank.T)
    filterEnergies = np.where(filterEnergies == 0, np.finfo(float).eps, filterEnergies)
    filterEnergies = 10 * np.log10(filterEnergies)

    # Normalized filter energies.
    filterEnergies -= np.mean(filterEnergies, axis=0) + 1e-8

    # mfcc = dct(filterEnergies, type=2, axis=1, norm="ortho")[
    #     :, 1 : (numCeps + 1)
    # ]  # Keep 2-13

    # n = np.arange(mfcc.shape[1])
    # lift = 1 + (cepLifter / 2) * np.sin(np.pi * n / cepLifter)
    # mfcc *= lift

    # mfcc -= np.mean(mfcc, axis=0) + 1e-8

    return filterEnergies
