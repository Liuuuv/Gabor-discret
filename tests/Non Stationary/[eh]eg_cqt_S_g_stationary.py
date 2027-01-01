import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt
import soundfile



xi_min: int = 1
xi_max: int = 650
num_bins: int = 12
base: float = 2.0
L = 500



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
def case_stationary_gabor(alpha: int, beta: int, L: int):
    """Construct a sequence of window (g_l = M_{beta * l} g) such that { T_{alpha * k} g_l | k,l } = { T_{alpha * k} M_{beta * l} g | k,l }.

    Args:
        alpha (int): _description_
        beta (int): _description_
        L (int): _description_

    Returns:
        _type_: _description_
    """
    assert gb.verifications.verify_parameters(alpha, beta, L)
    alpha_t: int = L // alpha
    beta_t: int = L // beta
    num_windows = beta_t
    d_windows = [
            gb.windows.gaussian(
            sigma = 0.5,
            length = L
        )
            for _ in range(num_windows)
    ]

    ## do modulations
    for i in range(num_windows):
        j = np.arange(L)
        d_windows[i] *= np.exp(2j * np.pi * i * j * beta / L)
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



print('Constructiong windows')
alpha = 5
beta = 25
d_windows = case_stationary_gabor(alpha, beta, L)
betas = np.ones(num_windows) * alpha
print('Windows are constructed!')


### PLOT
fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)



######### PLOT THE WINDOWS IN THE FOURIER DOMAIN #########
# plot_center_frequencies = center_frequencies.copy()
# plot_center_frequencies[:len(plot_center_frequencies) // 2] = center_frequencies[len(plot_center_frequencies) // 2:]
# plot_center_frequencies[len(plot_center_frequencies) // 2:] = center_frequencies[:len(plot_center_frequencies) // 2]
# plot_center_frequencies[:len(plot_center_frequencies) // 2] -= L
# for i in range(num_windows):
    
#     gb.plotting.plot_window(
#         d_window=(d_windows[i]),
#         ax=axes[0],
#         # max_time=L
#     )
#     axes[0].axvline(x=plot_center_frequencies[i] / L, color='red', linestyle='--', alpha=0.6)
    
    
#     d_windows[i] = np.fft.ifft(d_windows[i])
    

### END PLOT
    
    
    
    
        


    # d_windows = [
    #     np.fft.ifft(d_window_fourier) for d_window_fourier in d_windows_fourier
    # ]

########################################



# d_windows = case_stationary_gabor()
# d_windows = case_ns1_stationary_gabor()
print('End constructiong windows')



matrix = gb.construct_non_stationary_operator_matrix(
    d_windows=d_windows,
    betas=betas
)

# print(np.linalg.inv(matrix))


axes[0].imshow(np.abs(matrix))
axes[0].set_title("Non stationnary $S_{g}$")




fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()

