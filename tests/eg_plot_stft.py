import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt



L = 2**10
def get_signal() ->  np.ndarray:
    signal = np.zeros(L)
    for i in range(L):
        t = i / L
        signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (40 * t + 10) * t)
    return signal
    
signal = get_signal()


d_window = gb.windows.gaussian(
    sigma = 0.2,
    length = L
)


fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)

tolerance = 1e-5
stft = gb.stft(
    signal=signal,
    d_window=d_window
)

gb.plotting.plot_stft(
    stft_raw=stft,
    ax=axes[0],
    title="Short time Fourier transform",
    time_step=10,
    freq_step=1
)

# gb.plotting.plot_stft_arg(
#     stft_raw=stft,
#     ax=axes[1],
#     title="Short time Fourier transform",
#     tolerance=tolerance
#     # time_step=10,
#     # freq_step=10
# )

fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()
# plt.show(block=False)
