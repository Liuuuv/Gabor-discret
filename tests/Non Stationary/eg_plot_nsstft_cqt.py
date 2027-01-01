import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt
import soundfile



xi_min: int = 25
xi_max: int = 3_800
# xi_max: int = np.inf
num_bins: int = 5
base: float = 2.0
L = 10_000

PLOT_FOURIER_WINDOWS: bool = False
PLOT_FOURIER_WINDOWS: bool = True

NSSTFT_SAME_HEIGHT: bool = False
NSSTFT_SAME_HEIGHT: bool = True


def get_signal() ->  np.ndarray:
    signal = np.zeros(L)
    for i in range(L):
        t = i / L
        signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (1500 * t) * t)
        if t >= 0.25 and t <= 0.75:
            signal[i] += np.sin(2 * np.pi * (500) * t)
        if t >= 0.15:
            signal[i] += np.sin(2 * np.pi * 120 * t)
    return signal
    
signal = get_signal()


################ SOUND ################
# # file_path = "kawaki_wo_ameku_short_piano.mp3"
# # file_path = "kawaki_wo_ameku_short.wav"
# # file_path = "kawaki_wo_ameku_short2.wav"
# file_path = "kawaki_wo_ameku.wav"

# sr: int = 12_000
# signal, signal_duration = gb.signals.signal_from_file(
#     file_path,
#     sr = sr
# )

# signal = signal[sr * 242: sr * 244]
# soundfile.write('kawaki_wo_ameku_short2.wav', signal, samplerate=sr)
#######################################



d_windows, center_frequencies = gb.windows.construct_cqt_windows_hann(
    L,
    xi_min,
    xi_max,
    num_bins,
    base
)




######### PLOT THE WINDOWS IN THE FOURIER DOMAIN #########
if PLOT_FOURIER_WINDOWS:
    
    fig, axes = gb.plotting.create_subplots(
        shape=(1,1)
    )
    
    plot_center_frequencies = center_frequencies.copy()
    plot_center_frequencies[:len(plot_center_frequencies) // 2] = center_frequencies[len(plot_center_frequencies) // 2:]
    plot_center_frequencies[len(plot_center_frequencies) // 2:] = center_frequencies[:len(plot_center_frequencies) // 2]
    plot_center_frequencies[:len(plot_center_frequencies) // 2] -= L
    for i in range(len(d_windows)):
        
        gb.plotting.plot_window(
            d_window=np.fft.fft(d_windows[i]),
            ax=axes[0],
            # max_time=L
        )
        axes[0].axvline(x=plot_center_frequencies[i] / L, color='red', linestyle='--', alpha=0.6)
    
    axes[0].set_title("Windows used (Fourier domain)")
    fig.set_figwidth(10)
    fig.set_figheight(7)
##########################################################









# matrix = gb.construct_non_stationary_operator_matrix(
#     d_windows=d_windows,
#     betas=betas
# )

# print(np.linalg.inv(matrix))

# plt.figure()
# plt.imshow(np.abs(matrix))
# plt.title("Non stationnary $S$")
# plt.show()

fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)

# tolerance = 1e-5
nsstft = gb.nsstft(
    signal=signal,
    d_windows=d_windows
    
)
gb.plotting.plot_nsstft(
    nsstft_raw=nsstft,
    ax=axes[0],
    center_frequencies=center_frequencies,
    title="Non-stationary STFT",
    full_plot=False,
    max_points=np.inf,
    same_height=NSSTFT_SAME_HEIGHT
    # full_plot=True
)


print("len(center_frequencies) ", len(center_frequencies))




axes[0].set_ylabel("Fréquence (Hz)")




fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()

