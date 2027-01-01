import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt
import soundfile



xi_min: int = 75
# xi_max: int = 650
xi_max: int = np.inf
num_bins: int = 5
base: float = 2.0
L = 7_500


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



######## non stationary gabor ########
## construct in Fourier domain
def compactly_supported(t: float, width: float):
    ## width because otherwise it wraps. No way to know.
    ## supported on [-width/2, width/2]
    
    t = np.real(t)
    t = (t + 0.5) % 1.0 - 0.5
    
    # return np.exp(- np.pi * (t / 0.01) ** 2)
    return np.where(
        np.abs(t) < .5 * width,
        1.0 - 0.5 * (1 - np.cos(2.0 * np.pi * t / width)),
        0.0
    )



d_windows = []



print('Constructiong windows')
d_windows, center_frequencies = gb.windows.construct_cqt_windows_hann(
    L,
    xi_min,
    xi_max,
    num_bins,
    base
)
print('Windows are constructed!')
num_windows = len(d_windows)

### PLOT
fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)



######### PLOT THE WINDOWS IN THE FOURIER DOMAIN #########
# num_windows = num_windows // 2
plot_center_frequencies = center_frequencies.copy()
plot_center_frequencies[:len(plot_center_frequencies) // 2] = center_frequencies[len(plot_center_frequencies) // 2:]
plot_center_frequencies[len(plot_center_frequencies) // 2:] = center_frequencies[:len(plot_center_frequencies) // 2]
plot_center_frequencies[:len(plot_center_frequencies) // 2] -= L
for i in range(num_windows):
    
    gb.plotting.plot_window(
        d_window=np.fft.fft(d_windows[i]),
        ax=axes[0],
        zorder=2
        # max_time=L
    )
    axes[0].axvline(x=plot_center_frequencies[i] / L, color='red', linestyle='--', alpha=0.6, zorder=1)

########################################


# axes[0].set_ylabel("Value")
# axes[0].set_xlabel("")
axes[0].set_title("Windows used (Fourier domain)")




fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()

