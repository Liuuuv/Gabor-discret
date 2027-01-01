# %%
import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt



L = 500
def get_signal() ->  np.ndarray:
    signal = np.zeros(L)
    for i in range(L):
        t = i / L
        signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (40 * t + 10) * t)
    return signal
    
signal = get_signal()
signal = np.random.rand(L)

alpha = 25
beta = 10
assert gb.verify_parameters(alpha, beta, L)


fig, axes = gb.plotting.create_subplots(
    shape=(4,1)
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
d_canonical_dual_slow = gb.dual_window.compute_dual_window_invert(
    d_window=d_window,
    alpha=alpha,
    beta=beta
)

gb.plotting.plot_signal(
    signal=signal,
    ax=axes[0],
    title="Original signal"
)


stft = gb.stft(
    signal=signal,
    d_window=d_window
)

gb.plotting.plot_stft(
    stft_raw=stft,
    ax=axes[1],
    sr=L,
    title="Short time Fourier transform",
    # time_step=10,
    # freq_step=10
)

reconstructed_signal = gb.istft(
    coefs=stft,
    d_dual_window=d_canonical_dual_slow,
    alpha=alpha,
    beta=beta
)
reconstructed_signal = np.real(reconstructed_signal)

gb.plotting.plot_signal(
    signal=reconstructed_signal,
    ax=axes[2],
    title="Reconstruced signal"
)

gb.plotting.plot_signal(
    signal=np.abs(reconstructed_signal - signal),
    ax=axes[3],
    title="Error",
    color='red'
)

print('scalar product', gb.scalar_product(d_canonical_dual, d_window))
print(reconstructed_signal[:5])
print(signal[:5])

fig.set_figwidth(10)
fig.set_figheight(7)


import matplotlib as mpl
mpl.rcParams['path.simplify'] = True
mpl.rcParams['path.simplify_threshold'] = 1.0


plt.show()

# %%
