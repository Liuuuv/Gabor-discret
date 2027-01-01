import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt


## NOT FINISHED


L = 500
def get_signal() ->  np.ndarray:
    signal = np.zeros(L)
    for i in range(L):
        t = i / L
        signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (40 * t + 10) * t)
    return signal
    
signal = get_signal()


alpha = 25
beta = 10
assert gb.verify_parameters(alpha, beta, L)
p,q = gb.compute_pq(alpha, beta, L)
assert (p, q) == (1, 2)

sigma: float = 0.015
d_window = gb.windows.gaussian(
    sigma = sigma,
    length = L
)
# d_window = gb.windows.hann(
#     length = L,
#     width=0.03
# )
# d_window = gb.windows.constant(
#     length = L,
#     width=(.5 * beta / L)
# )

support_size: int = gb.get_support_size(d_window)
print("support size of the window", support_size)
print(L//beta)
print("Painless: ", support_size <= L/beta)

# d_window = np.zeros(L)
# d_window[28] = 1


fig, axes = gb.plotting.create_subplots(
    shape=(1, 1)
)
axes = axes.ravel()

# fig = plt.figure(figsize=(16, 10))
# axes = [fig.add_subplot(*(1,1), 1, projection='3d')]


# d_dual_canonical = gb.dual_window.compute_dual_window(
#     d_window=d_window,
#     alpha=alpha,
#     beta=beta
# )




new_window = gb.zak_inverse(new_zak, alpha)

gb.plotting.plot_window(
    d_window=new_window,
    ax=axes[0],
    title="aaa"
)

real_dual_can = gb.dual_window.compute_dual_window(d_window, alpha, beta)

gb.plotting.plot_window(
    d_window=real_dual_can,
    ax=axes[0],
    color='black',
)

new_window[np.where(new_window < 1e-9)] = 0.0
print("Painless: ", support_size <= L/beta)
print("support size of the alternate dual", gb.get_support_size(new_window))



fig.set_figwidth(10)
fig.set_figheight(7)

plt.show()

