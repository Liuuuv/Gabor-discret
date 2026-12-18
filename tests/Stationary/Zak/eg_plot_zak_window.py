import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt





L = 3_000
alpha = 25
beta = 60
assert gb.verify_parameters(alpha, beta, L)

d_window = gb.windows.gaussian(
    sigma = 0.4,
    length = L
)
d_window = gb.windows.hann(
    length = L,
    width=0.01
)


# fig, axes = gb.plotting.create_subplots(
#     shape=(1,1)
# )
fig = plt.figure(figsize=(16, 10))
axes = [fig.add_subplot(*(1,1), 1, projection='3d')]


zak_coefs = gb.zak_transform(
    d_window=d_window,
    alpha=alpha
)

print("min zak", np.min(np.abs(zak_coefs)))

gb.plotting.plot_zak_transform(
    zak_coefs=zak_coefs,
    ax=axes[0],
    title="Zak transform"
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
