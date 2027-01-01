import matplotlib.pyplot as plt
import numpy as np

import gabor_liv as gb















L = 1_500
alpha = 25
beta = 30


def get_signal() ->  np.ndarray:
    signal = np.zeros(L)
    for i in range(L):
        t = i / L
        signal[i] = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * (40 * t + 10) * t) + np.sin(2 * np.pi * (5 * t ** 4 + 5) * t)
    return signal
    
signal = get_signal()


assert gb.verify_parameters(alpha, beta, L)
p,q = gb.compute_pq(alpha, beta, L)
assert (p, q) == (1, 2)


d_window = gb.windows.gaussian(
    sigma = 0.05,
    length = L
)
# d_window = gb.windows.hann(
#     length = L,
#     width=0.03
# )
# d_window = gb.windows.bspline_window(
#     length = L,
#     support=0.032 * L,
#     order=5
# )



fig, axes = gb.plotting.create_subplots(
    shape=(2,1)
)


# plt.subplots_adjust(hspace=1.5)
plt.subplots_adjust(
    top=0.95,      # Espace au-dessus du premier graphique (1.0 = bord haut)
    bottom=0.05,   # Espace en-dessous du dernier graphique (0.0 = bord bas)
    hspace=0.8     # Espace entre les graphiques
)




zak_g = gb.zak_transform(d_window, alpha)

basis_k_perp = gb.dual_window.build_xi(zak_g)
basis_k = gb.dual_window.build_chi(zak_g)


k = 0
n = 0

alpha_t = L // alpha
norm_squared = np.zeros_like(zak_g)
for j in range(alpha):
    for nu in range(alpha_t):
        norm_squared[j, nu] += np.abs(zak_g[j, nu]) ** 2 + np.abs(zak_g[j, (nu + alpha_t // 2) % alpha_t]) ** 2

zak_dual = np.zeros_like(zak_g)
for j in range(alpha):
    for nu in range(alpha_t // 2):
        ## fourier
        # t_j_nu = (1 / np.sqrt(alpha * alpha_t)) * np.exp((2j * np.pi * k * j / alpha) + (2j * np.pi * n * nu / alpha_t))
        
        ## indicatrice
        # t_j_nu = 1 if (k, n) == (j, nu) else 0
        
        t_j_nu = 1
        
        zak_dual[j, nu] = t_j_nu * np.conj(zak_g[j, nu + alpha_t // 2]) + zak_g[j, nu] / (alpha * norm_squared[j, nu])
        zak_dual[j, nu + alpha_t // 2] = t_j_nu * -np.conj(zak_g[j, nu]) + zak_g[j, nu + alpha_t // 2] / (alpha * norm_squared[j, nu])

dual_test = gb.zak_inverse(zak_dual, alpha)





canonical_dual = gb.dual_window.compute_dual_window(d_window, alpha, beta)

# plot_window(exp_part, axes[2], label=f"Modulation")
gb.plotting.plot_window(
    d_window=dual_test - canonical_dual,
    ax=axes[0],
    title="Constructed dual"
)

# gb.plotting.plot_window(
#     d_window=canonical_dual,
#     ax=axes[0],
#     color="green",
#     linestyle='--'
# )

# gb.plotting.plot_signal(
#     signal=signal,
#     ax=axes[1],
#     title="Signal"
# )



signal_stft = gb.stft(
    signal=signal,
    d_window=d_window
)
reconstructed_signal = gb.istft(
    coefs=signal_stft,
    d_dual_window=dual_test,
    alpha=alpha,
    beta=beta
)
# gb.plotting.plot_signal(
#     signal=reconstructed_signal,
#     ax=axes[2],
#     title="Reconstructed"
# )

gb.plotting.plot_signal(
    signal=np.abs(signal - reconstructed_signal),
    ax=axes[1],
    title="Error"
)



##### PLOT ZAK
# fig = plt.figure(figsize=(16, 10))
# axes = [fig.add_subplot(*(1,1), 1, projection='3d')]

# gb.plotting.plot_zak_transform(
#     zak_coefs=zak_dual,
#     ax=axes[0],
#     title="Zak transform"
# )
###############


##### PRINT RECONSTUCTION ERROR
print(
    "error max", gb.get_reconstruction_error(
        signal,
        alpha,
        beta,
        d_window,
        dual_test,
        # gb.dual_window.compute_dual_window(d_window, alpha, beta),
    )
)
####################





fig.set_figwidth(10)
fig.set_figheight(7)

plt.show()














