# %%
import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt



# file_path = "kawaki_wo_ameku.wav"
file_path = "kawaki_wo_ameku_short_piano.mp3"
# file_path = "kawaki_wo_ameku_short.wav"
sr = 4_000
signal, signal_duration = gb.signals.signal_from_file(
    file_path,
    # sr = 12_000
    sr = sr
)
L = len(signal)


d_window = gb.windows.gaussian(
    sigma = 0.05,
    length = L
)

fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)

stft = gb.stft(
    signal=signal,
    d_window=d_window
)

# gb.plotting.plot_stft(
#     stft_raw=stft,
#     ax=axes[0],
#     title="Short time Fourier transform",
#     time_step=8,
#     freq_step=1,
#     # tolerance=0.01,
#     # max_freq=sr/2,
#     # max_point=450_000,
#     max_point=1_500_000,
#     log_scale=False,
#     max_time=signal_duration
#     # show_full=True
# )

gb.plotting.plot_stft(
    stft_raw=stft,
    ax=axes[0],
    title="STFT",
    time_step=8,
    freq_step=1,
    sr=sr,
    # log_scale=True,
    # tolerance=0.01,
    # max_freq=sr/2,
    max_point=750_000,
    # show_full=True
)

fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()
# plt.show(block=False)

# input("Appuie sur Entrée pour terminer le programme...")
# %%
