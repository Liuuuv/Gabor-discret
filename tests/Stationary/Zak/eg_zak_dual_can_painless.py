import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt




L = 1_500
alpha = 25
beta = 30
assert gb.verify_parameters(alpha, beta, L)
p,q = gb.compute_pq(alpha, beta, L)
assert (p, q) == (1, 2)

sigma: float = 0.015
# d_window = gb.windows.gaussian(
#     sigma = sigma,
#     length = L
# )
d_window = gb.windows.hann(
    length = L,
    width=0.02
)
# d_window = gb.windows.constant(
#     length = L,
#     width=(.5 * beta / L)
# )

support_size: int = gb.get_support_size(d_window)
print("support size", support_size)
print(L//beta)
print("Painless: ", support_size <= L/beta)

# d_window = np.zeros(L)
# d_window[28] = 1


fig, axes = gb.plotting.create_subplots(
    shape=(1, 1)
)


print('PAINLESS CASE IS NEEDED')

alpha_t: int = L // alpha

mult = np.zeros(L)
for j in range(L):
    for k in range(alpha_t):
        mult[j] += np.abs(d_window[(j - alpha * k) % L]) ** 2

print("Minimum mult :", np.min(mult))
print("Maximum mult :", np.max(mult))
print("Conditionnement :", np.max(mult) / np.min(mult))
if np.min(np.abs(mult)) < 1e-8:
    assert 1 == 0, "NOT A FRAME"

# plt.plot(np.arange(0,L), mult)
# plt.show()


zak_coefs = gb.zak_transform(
    d_window=d_window,
    alpha=alpha
)

zak_dual_canonique_essaie = np.zeros_like(zak_coefs)
for j in range(alpha):
    for nu in range(alpha_t):
        zak_dual_canonique_essaie[j, nu] = zak_coefs[j, nu] / mult[j]
        zak_dual_canonique_essaie[j, nu] *= beta / L

# print("zak_dual_canonique_essaie, zak_dual_canonique_essaie",zak_dual_canonique_essaie)

constructed_dual = gb.zak_inverse(zak_dual_canonique_essaie, alpha)

# gb.plotting.plot_window(
#     d_window=constructed_dual,
#     ax=axes[0],
#     title="constructed dual"
# )

real_dual_can = gb.dual_window.compute_dual_window(d_window, alpha, beta)
gb.plotting.plot_window(
    d_window=real_dual_can,
    ax=axes[0],
    color = 'purple'
)

gb.plotting.plot_window(
    d_window=gb.zak_inverse(gb.zak_transform(real_dual_can, alpha), alpha),
    ax=axes[0],
    color = 'green'
)


# gb.plotting.plot_window(
#     d_window=d_window,
#     ax=axes[0],
#     color = 'black'
# )



fig.set_figwidth(10)
fig.set_figheight(7)

plt.show()



