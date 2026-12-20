import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt
import soundfile



L = 1_500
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
# file_path = "kawaki_wo_ameku_short_piano.mp3"
# file_path = "kawaki_wo_ameku_short.wav"
# file_path = "kawaki_wo_ameku_short2.wav"
file_path = "kawaki_wo_ameku.wav"

sr: int = 12_000
signal, signal_duration = gb.signals.signal_from_file(
    file_path,
    sr = sr
)

signal = signal[sr * 242: sr * 244]
soundfile.write('kawaki_wo_ameku_short2.wav', signal, samplerate=sr)
#######################################


L = len(signal)




# num_windows = 25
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
def compactly_supported(t: float):
    # return np.exp(- np.pi * (t / 0.01) ** 2)
    width: float = 50 / L
    return np.where(
        np.abs(t) < width * .5,
        1.0 - 0.5 * (1 - np.cos(2.0 * np.pi * t / width)),
        0.0
    )





d_windows = []
xi_min: int = 1.0
# xi_max: int = 3500
base: float = 2.0
# power_max: int = np.ceil(np.log(xi_max) / np.log(base))
num_bins: int = 96
N = int(np.floor(num_bins * np.log2((L / 2) / xi_min)))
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
                        lambda t: compactly_supported(t / 2 * xi_min),
                        L
                    )
                )
                center_frequencies.append(0.0)
            else:
                d_windows.append(
                    gb.discretization.discretize_window(
                        lambda t: compactly_supported((t - 0.5) / (L - 2 * center_frequencies[N])),
                        L
                    )
                )
                center_frequencies.append(L // 2)
            continue
        
        
        if i <= N:
            freq_i: float = xi_min * base ** ((i - 1) / num_bins)
        else:
            freq_i: float = 1 - center_frequencies[2 * N + 2 - i]
        
        center_frequencies.append(freq_i)
        
        if i <= N:
            Omega_i = freq_i / Q_factor
        else:
            Omega_i = center_frequencies[2 * N + 2 - i] / Q_factor

        # print("i=", i, "Omega_i=", Omega_i)
            
            
        d_windows.append(
            gb.discretization.discretize_window(
                lambda t: compactly_supported(((t - freq_i / L) / (Omega_i)) ),
                L
            )
        )
    
    return d_windows, np.array(center_frequencies)


print('Constructiong windows')
d_windows, center_frequencies = case_ns2_stationary_gabor()
print('Windows are constructed!')


### PLOT
fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)



######### PLOT THE WINDOWS IN THE FOURIER DOMAIN #########
# num_windows = num_windows // 2
for i in range(num_windows):
    
    gb.plotting.plot_window(
        d_window=(d_windows[i]),
        ax=axes[0],
        # max_time=L
    )
    # axes[0].axvline(x=center_frequencies[i], color='red', linestyle='--', alpha=0.6)
    
    
    d_windows[i] = np.fft.ifft(d_windows[i])
    


fig.set_figwidth(10)
fig.set_figheight(7)
# plt.show()
# plt.close()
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

