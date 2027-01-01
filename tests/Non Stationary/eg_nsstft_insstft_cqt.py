import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt
import soundfile



xi_min: int = 25
xi_max: int = 3800
# xi_max: int = np.inf
num_bins: int = 5
base: float = 2.0
L = 10_000

PLOT_FOURIER_WINDOWS: bool = False
# PLOT_FOURIER_WINDOWS: bool = True

NSSTFT_SAME_HEIGHT: bool = False
# NSSTFT_SAME_HEIGHT: bool = True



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





d_windows, center_frequencies, supports_widths = gb.windows.construct_cqt_windows_hann(
    L,
    xi_min,
    xi_max,
    num_bins,
    base,
    return_supports_widths=True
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
    shape=(5,1)
)

gb.plotting.plot_signal(
    signal=signal,
    ax=axes[0]
)

# for d_window in d_windows:
#     gb.plotting.plot_window(
#         d_window=d_window,
#         ax=axes[1],
#         title="Windows",
#         color="green"
#     )
colors = plt.cm.summer(np.linspace(0, 1, len(d_windows)))
for d_window, color in zip(d_windows, colors):
    gb.plotting.plot_window(
        d_window=d_window,
        ax=axes[1],
        title="Windows",
        color=color
    )


# tolerance = 1e-5
nsstft = gb.nsstft(
    signal=signal,
    d_windows=d_windows
    
)

fig2, axes2 = gb.plotting.create_subplots(
    shape=(1,1)
)
gb.plotting.plot_nsstft(
    nsstft_raw=nsstft,
    ax=axes2[0],
    center_frequencies=center_frequencies,
    title="Non-stationary STFT",
    full_plot=False,
    max_points=np.inf,
    same_height=NSSTFT_SAME_HEIGHT
)


########## RECONSTRUCTION ##########
## choose alpha_l small enough

def compute_alphas(L, supports_widths):
    alphas_max = L / np.asarray(supports_widths)
    # print('alphas max', alphas_max)

    divisors = np.arange(1, L + 1)
    divisors = divisors[L % divisors == 0]

    alphas = np.array([
        divisors[divisors <= a].max()
        for a in alphas_max
    ], dtype=int)

    return alphas
alphas = compute_alphas(L, supports_widths)

# print("supports_widths", supports_widths)
# print("alphas",alphas)




d_canonical_dual_windows = gb.dual_window.compute_ns_canonical_duals_painless(
    d_windows=[np.fft.fft(d_window) for d_window in d_windows],
    betas=alphas
)
d_canonical_dual_windows = [np.fft.ifft(d_canonical_dual_window) for d_canonical_dual_window in d_canonical_dual_windows]

# for d_canonical_dual_window in d_canonical_dual_windows:
#     gb.plotting.plot_window(
#         d_window=d_canonical_dual_window,
#         ax=axes[2],
#         title="Dual windows",
#         color="purple"
#     )

colors = plt.cm.summer(np.linspace(0, 1, len(d_canonical_dual_windows)))
for d_canonical_dual_window, color in zip(d_canonical_dual_windows, colors):
    gb.plotting.plot_window(
        d_window=d_canonical_dual_window,
        ax=axes[2],
        title="Dual windows",
        color=color
    )

reconstructed_signal = gb.insstft(
    coefs=nsstft,
    # coefs=sampled_coefs,
    d_dual_windows=d_canonical_dual_windows,
    alphas=alphas
)

gb.plotting.plot_signal(
    signal=reconstructed_signal,
    ax=axes[3],
    title="Reconstructed signal"
)


gb.plotting.plot_signal(
    signal=np.abs(reconstructed_signal - signal) / gb.norm(signal),
    ax=axes[4],
    title="error"
)

num_point_used: int = np.sum(L // alphas)
print("Number of point used:",num_point_used)




fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()

