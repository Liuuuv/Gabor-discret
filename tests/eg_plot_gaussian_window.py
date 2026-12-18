import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt

plt.close()

signal = np.sin(
    2 * np.pi * 0.05 * np.arange(1024)
)


d_window = gb.windows.gaussian(
    sigma = 0.2,
    length = 256
)



fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)

gb.plotting.plot_window(
    d_window=d_window,
    ax=axes[0],
    title="Gaussian window"
)


fig.set_figwidth(5)
fig.set_figheight(3)


plt.show()