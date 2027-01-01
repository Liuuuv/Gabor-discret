import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt
import soundfile



L = 15_000
# L = 500
def get_signal() ->  np.ndarray:
    signal = np.zeros(L)
    for i in range(L):
        t = i / L
        signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (150 * t) * t)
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


L = len(signal)




num_windows = L


######## stationary gabor ########
def case_stationary_gabor():
    d_windows = [
            gb.windows.gaussian(
            sigma = 0.1,
            length = L
        )
            for _ in range(num_windows)
    ]

    ## do modulations
    for i in range(num_windows):
        j = np.arange(L)
        d_windows[i] *= np.exp(2j * np.pi * i * j / L)
    return d_windows
##################################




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
xi_min: int = 1
xi_max: int = 650
base: float = 2.0
# # power_max: int = np.ceil(np.log(xi_max) / np.log(base))
num_bins: int = 12
## search for N
N = 0
N_max = int(np.floor(num_bins * np.log2((L / 2) / xi_min)))
for n in range(1, N_max + 1):
    if xi_min * base ** (n / num_bins) >= xi_max:
        N = n
        break
if N == 0: ## xi_max too large
    N = N_max

num_windows = 2 * N + 2


def case_ns2_stationary_gabor():
    center_frequencies = []
    
    Q_factor: float = 1 / (2 ** (1/num_bins) - 2 ** (-1/num_bins))
    print("Q_factor",Q_factor)
    for i in range(2 * N + 2):
        if i == 0 or i == N + 1:
            if i == 0:
                d_windows.append(
                    gb.discretization.discretize_window(
                        lambda t: compactly_supported(t, 2 * xi_min / L),
                        L
                    )
                )
                center_frequencies.append(0.0)
            else:
                d_windows.append(
                    gb.discretization.discretize_window(
                        lambda t: compactly_supported((t - 0.5), 1.0 - 2 * center_frequencies[N] / L),
                        L
                    )
                )
                center_frequencies.append(L // 2)
            continue
        
        
        if i <= N:
            freq_i: float = xi_min * base ** ((i - 1) / num_bins)
        else:
            freq_i: float = L - center_frequencies[2 * N + 2 - i]
        
        center_frequencies.append(freq_i)
        
        if i <= N:
            Omega_i = freq_i / Q_factor
        else:
            Omega_i = center_frequencies[2 * N + 2 - i] / Q_factor

        
        
        d_windows.append(
            gb.discretization.discretize_window(
                lambda t: compactly_supported( ((t - freq_i / L)), Omega_i / L ),
                L
            )
        )
    
    return d_windows, np.array(center_frequencies)




##################################
# def hann_wrapped(t, c, h):
#     return compactly_supported(t - c, h)
#     """Hann de demi-largeur h, centrée en c, périodique (t, c, h en unités de t, période 1)."""
#     d = (np.real(t) - c + 0.5) % 1.0 - 0.5
#     return np.where(
#         np.abs(d) < h,
#         0.5 * (1 + np.cos(np.pi * d / h)),
#         0.0
#     )

# def case_ns2_stationary_gabor():
#     # centres de la moitié positive : 0, xi_min * base^((i-1)/num_bins) pour i=1..N, puis L/2
#     pos = [0.0] + [xi_min * base ** ((i - 1) / num_bins) for i in range(1, N + 1)] + [L / 2]

#     # demi-largeurs (en échantillons) : support = [c_{i-1}, c_{i+1}]
#     halfw = []
#     for i, c in enumerate(pos):
#         if i == 0:                       # DC : support [-c_1, c_1]
#             h = pos[1]
#         elif i == len(pos) - 1:          # Nyquist : support [c_N, L - c_N]
#             h = L / 2 - pos[-2]
#         else:                            # interieur : support de largeur c_{i+1} - c_{i-1}
#             h = (pos[i + 1] - pos[i - 1]) / 2
#         halfw.append(h)

#     # miroirs (fréquences négatives) : centre L - c, même largeur
#     centers = pos + [L - pos[i] for i in range(N, 0, -1)]
#     halfw   = halfw + [halfw[i] for i in range(N, 0, -1)]

#     d_windows = [
#         gb.discretization.discretize_window(
#             lambda t, c=c, h=h: hann_wrapped(t, c / L, h / L), L
#         )
#         for c, h in zip(centers, halfw)
#     ]
    
#     #### temp
#     # d_windows = [
#     #     gb.discretization.discretize_window(
#     #         lambda t: compactly_supported(t), L
#     #     )
#     #     for i in range(num_windows)
#     # ]
#     # print(d_windows[0])
#     ################
    
#     return d_windows, np.array(centers)
##################################


# d_windows, center_frequencies = case_ns2_stationary_gabor()
# num_windows = len(d_windows)   # = 2N + 2



print('Constructiong windows')
d_windows, center_frequencies = case_ns2_stationary_gabor()
print('Windows are constructed!')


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
        d_window=(d_windows[i]),
        ax=axes[0],
        # max_time=L
    )
    axes[0].axvline(x=plot_center_frequencies[i] / L, color='red', linestyle='--', alpha=0.6)
    
    
    d_windows[i] = np.fft.ifft(d_windows[i])
    

### END PLOT
    
    
    
    
        


    # d_windows = [
    #     np.fft.ifft(d_window_fourier) for d_window_fourier in d_windows_fourier
    # ]

########################################



# d_windows = case_stationary_gabor()
# d_windows = case_ns1_stationary_gabor()
print('End constructiong windows')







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
    # full_plot=True
)


print("len(center_frequencies) ", len(center_frequencies))




axes[0].set_ylabel("Fréquence (Hz)")




fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()

