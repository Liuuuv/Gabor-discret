# %%
import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt



# file_path = "kawaki_wo_ameku.wav"
file_path = "kawaki_wo_ameku_short_piano.mp3"
signal, signal_duration = gb.signals.signal_from_file(
    file_path,
    sr = 5_000
)
L = len(signal)



fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)


gb.plotting.plot_signal(
    signal=signal,
    ax=axes[0],
    max_time=signal_duration
)

fig.set_figwidth(10)
fig.set_figheight(7)


import matplotlib as mpl
mpl.rcParams['path.simplify'] = True
mpl.rcParams['path.simplify_threshold'] = 1.0


plt.show()

# %%
