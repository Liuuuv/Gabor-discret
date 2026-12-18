import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt
import soundfile



# L = 500
# def get_signal() ->  np.ndarray:
#     signal = np.zeros(L)
#     for i in range(L):
#         t = i / L
#         signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (40 * t + 10) * t) + np.sin(2 * np.pi * 120 * t)
#     return signal
    
# signal = get_signal()


################ SOUND ################
# file_path = "kawaki_wo_ameku_short_piano.mp3"
file_path = "kawaki_wo_ameku_short.wav"
# file_path = "kawaki_wo_ameku.wav"

sr: int = 12_000
signal, signal_duration = gb.signals.signal_from_file(
    file_path,
    sr = sr
)

# signal = signal[sr * 60: sr * 62]
# soundfile.write('kawaki_wo_ameku_short.wav', signal, samplerate=sr)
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



######## non stationary gabor 1 ########
## construct in Fourier domain
def get_window_compactly_supported() -> np.ndarray:
    # h = np.zeros(L)
    # for i in range(L):
    #     t = i / L
    #     signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (40 * t + 10) * t)
    # return signal
    return gb.windows.gaussian(
        sigma = 0.01,
        length = L
    )

def case_ns1_stationary_gabor():

    window_compactly_supported = get_window_compactly_supported()

    # plt.plot(np.arange(0,L), window_compactly_supported)
    # plt.show()

    d_windows_fourier = []
    xi_min: int = 20
    xi_max: int = 3500
    base: float = 2.0
    power_max: int = np.ceil(np.log(xi_max) / np.log(base))
    # num_bins: int = 40
    for i in range(num_windows):
        window_compactly_supported_n = np.zeros(L, dtype=np.complex128)
        for j_ in range(L):
            
            j: int = j_ if j_ < L // 2 else -(j_ - L // 2)
            
            # index: int = ((j - xi_min ** i) // (xi_min ** (i + 1) - xi_min ** (i - 1)))
            # index: int = ((j) // (xi_min ** (i + 1) - xi_min ** (i - 1)))
            
            # index: int = j
            index: int = j * (base) ** ((i / L) * power_max)
            
            
            index = int(index)
            if index < -L//2 or index > L//2:
                continue
            # print("index AVANT,",index)
            
            window_compactly_supported_n[(j)] = window_compactly_supported[(index)]
        
        window_compactly_supported_n = np.roll(window_compactly_supported_n, int((i / num_windows) * (L // 2))) ## L PLUTOT MAIS BON
        d_windows_fourier.append(
            window_compactly_supported_n
        )


    # d_windows = [
    #     np.fft.ifft(d_window_fourier) for d_window_fourier in d_windows_fourier
    # ]

    #### PLOT
    # fig, axes = gb.plotting.create_subplots(
    #     shape=(num_windows,1)
    # )


    # for i in range(num_windows):
        
    #     gb.plotting.plot_window(
    #         d_window=d_windows_fourier[i],
    #         ax=axes[i]
    #     )

    # fig.set_figwidth(10)
    # fig.set_figheight(7)
    # plt.show()
    #### END PLOT

##################################

######## non stationary gabor 2 ########
## construct in Fourier domain
def compactly_supported(t: float):
    return np.exp(- np.pi * (t / 0.4) ** 2)

def case_ns2_stationary_gabor():

    

    d_windows = []
    xi_min: int = 8
    xi_max: int = 3500
    base: float = 2.0
    # power_max: int = np.ceil(np.log(xi_max) / np.log(base))
    num_bins: int = 25
    
    
    ##############
    num_windows = int(np.floor(num_bins * np.log2((L / 2) / xi_min)))
    
    
    
    Q_factor: float = 1 / (2 ** (1/num_bins) - 2 ** (-1/num_bins))
    print("Q_factor",Q_factor)
    for i in range(num_windows):
        window_compactly_supported_n = np.zeros(L, dtype=np.complex128)
            
        freq_i: float = xi_min * base ** (i / num_bins)
        if i == 0 or i == num_windows - 1:
            Omega_i = freq_i / Q_factor
        else:
            Omega_i = (xi_min * base ** ((i + 1) / num_bins) - xi_min * base ** ((i - 1) / num_bins))
        
        # print("i=", i, "Omega_i=", Omega_i)
            
            
        d_windows.append(
            gb.discretization.discretize_window(
                lambda t: compactly_supported(t * Omega_i) * np.exp(-2j * np.pi * t * freq_i),
                L
                
            )
        )
    
    
    
    ### PLOT
    # fig, axes = gb.plotting.create_subplots(
    #     shape=(num_windows,1)
    # )


    # for i in range(num_windows):
        
    #     gb.plotting.plot_window(
    #         d_window=d_windows[i],
    #         ax=axes[i]
    #     )

    # fig.set_figwidth(10)
    # fig.set_figheight(7)
    # plt.show()
    ### END PLOT
    
    
    
    return d_windows
        


    # d_windows = [
    #     np.fft.ifft(d_window_fourier) for d_window_fourier in d_windows_fourier
    # ]

    
    
########################################


print('Constructiong windows')
# d_windows = case_stationary_gabor()
# d_windows = case_ns1_stationary_gabor()
d_windows = case_ns2_stationary_gabor()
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
    title="Non-stationary STFT"
)


fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()
# plt.show(block=False)
