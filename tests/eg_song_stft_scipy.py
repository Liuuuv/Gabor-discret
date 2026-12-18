
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
import gabor_liv as gb


# file_path = "kawaki_wo_ameku.wav"
file_path = "kawaki_wo_ameku_short_piano.mp3"
# file_path = "kawaki_wo_ameku_short.wav"
sr = 2_000
signal, signal_duration = gb.signals.signal_from_file(
    file_path,
    sr = sr
)
L = len(signal)

# Fenêtre gaussienne
sigma = 0.05
n = np.arange(L) - L // 2
d_window = np.exp(-0.5 * (n / (sigma * L))**2)

# STFT avec scipy
freq, temps, Zxx = stft(
    signal,
    fs=sr,
    window=d_window,
    nperseg=L,
    noverlap=L-1,
    nfft=L,
    boundary='zeros',
    padded=True,
    scaling='spectrum'
)

fig, ax = plt.subplots(figsize=(10, 7))

result = np.abs(Zxx)**2

ax.imshow(
    result,
    extent=[
        temps[0],
        temps[-1],
        freq[0],
        freq[-1]
    ],
    origin='lower',
    aspect='auto',
    interpolation='nearest'
)

ax.set_title("Scipy STFT")
ax.set_xlabel("Time")
ax.set_ylabel("Frequency (Hz)")
ax.set_ylim(0, sr/2)

plt.tight_layout()
plt.show()
