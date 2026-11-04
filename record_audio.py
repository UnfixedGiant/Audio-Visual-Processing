import sounddevice as sd
import soundfile as sf


fs = 16000
seconds = 1

r = sd.rec(seconds * fs, samplerate=fs, channels = 1)
sd.wait()


sf.write('eval_audio/charlie_nedas_0.wav', r, fs)
