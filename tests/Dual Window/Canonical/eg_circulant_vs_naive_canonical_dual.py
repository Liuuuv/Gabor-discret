# %%
import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt



L = 500
signal = np.sin(
    2 * np.pi * 20 * np.arange(L) / L
) + np.sin(
    2 * np.pi * 5 * np.geomspace(1, 8, L)
)

alpha = 5
beta = 2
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

gb.plotting.plot_window(
    d_window=d_window,
    ax=axes[0],
    title="Window"
)

gb.plotting.plot_window(
    d_window=d_canonical_dual,
    ax=axes[1],
    title="Canonical dual window (circulant Fourier method)"
    
)

d_canonical_dual_slow = gb.dual_window.compute_dual_window_invert(
    d_window=d_window,
    alpha=alpha,
    beta=beta
)
gb.plotting.plot_window(
    d_window=d_canonical_dual_slow,
    ax=axes[2],
    title="Canonical dual window (inverting the matrix)"
)

gb.plotting.plot_window(
    d_window=np.abs(d_canonical_dual_slow - d_canonical_dual),
    ax=axes[3],
    title="Error"
)


fig.set_figwidth(10)
fig.set_figheight(6)


import matplotlib as mpl
mpl.rcParams['path.simplify'] = True
mpl.rcParams['path.simplify_threshold'] = 1.0

plt.tight_layout()
plt.show()

# %%
