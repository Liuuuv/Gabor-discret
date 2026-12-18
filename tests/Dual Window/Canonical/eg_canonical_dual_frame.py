# %%
import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt



# file_path = "kawaki_wo_ameku.wav"
file_path = "kawaki_wo_ameku_short_piano.mp3"
signal, signal_duration = gb.signals.signal_from_file(
    file_path,
    sr = 500
)
L = len(signal)

L = 500

alpha = 25
beta = 10
assert gb.verify_parameters(alpha, beta, L)


fig, axes = gb.plotting.create_subplots(
    shape=(2,1)
)

d_window = gb.windows.gaussian(
    sigma=0.1,
    length=L
)
d_canonical_dual = gb.dual_window.compute_dual_window(
    d_window=d_window,
    alpha=alpha,
    beta=beta
)

# gb.plotting.plot_signal(
#     signal=signal,
#     ax=axes[0]
# )


gb.plotting.plot_window(
    d_window=d_window,
    ax=axes[0],
    title="Window"
)

gb.plotting.plot_window(
    d_window=d_canonical_dual,
    ax=axes[1],
    title="Canonical dual window"
)


fig.set_figwidth(10)
fig.set_figheight(7)


import matplotlib as mpl
mpl.rcParams['path.simplify'] = True
mpl.rcParams['path.simplify_threshold'] = 1.0


plt.show()

# %%
