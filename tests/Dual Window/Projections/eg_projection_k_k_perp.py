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


# d_window = gb.windows.gaussian(
#     sigma = 0.4,
#     length = L
# )
d_window = gb.windows.hann(
    length = L,
    width=0.03
)
# d_window = gb.windows.bspline_window(
#     length = L,
#     support=0.1,
#     order=5
# )



fig, axes = gb.plotting.create_subplots(
    shape=(7,1)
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


canonical_dual_window = gb.dual_window.compute_dual_window(d_window, alpha, beta)


########## DUALE ORTH TOUT 1 ##########
# test = np.zeros(L, dtype=np.complex128)
# for j in range(alpha):
#     # for nu in range(beta, alpha_t):
#     test += xi[(j,beta+5)]
# plot_window(test, axes[10], label="duale à la main")
#######################################


d_test_window = d_window



# d_test_window = gb.dual_window.compute_min_support_dual(d_window, alpha, beta) - gb.dual_window.compute_dual_window(d_window, alpha, beta)
d_test_window = gb.dual_window.compute_min_support_dual(d_window, alpha, beta)

################################################################################
####################################################################
k = 4
n = 7

alpha_t = L // alpha
norm_squared = np.zeros_like(zak_g)
for j in range(alpha):
    for nu in range(alpha_t):
        norm_squared[j, nu] += np.abs(zak_g[j, nu]) ** 2 + np.abs(zak_g[j, (nu + alpha_t // 2) % alpha_t]) ** 2

zak_dual = np.zeros_like(zak_g)
for j in range(alpha):
    for nu in range(alpha_t // 2):
        ## fourier
        t_j_nu = (1 / np.sqrt(alpha * alpha_t)) * np.exp((2j * np.pi * k * j / alpha) + (2j * np.pi * n * nu / alpha_t))
        
        ## indicatrice
        t_j_nu = 1 if (k, n) == (j, nu) else 0
        
        # t_j_nu = j * nu
        
        zak_dual[j, nu] = t_j_nu * np.conj(zak_g[j, nu + alpha_t // 2]) + zak_g[j, nu] / (alpha * norm_squared[j, nu])
        zak_dual[j, nu + alpha_t // 2] = t_j_nu * -np.conj(zak_g[j, nu]) + zak_g[j, nu + alpha_t // 2] / (alpha * norm_squared[j, nu])

dual_test = gb.zak_inverse(zak_dual, alpha) - canonical_dual_window
d_test_window = dual_test
####################################################################
################################################################################

# plot_window(exp_part, axes[2], label=f"Modulation")
gb.plotting.plot_window(
    d_window=d_test_window,
    ax=axes[0],
    title="Fenêtre à approcher"
)

reconstructed = gb.dual_window.approximate_window_from_dual_dir(
    d_test_window,
    alpha=alpha,
    beta=beta,
    basis_k_perp=basis_k_perp,
    ax_to_plot=axes[2],
    fig=fig,
    ax_phase=axes[1]
)

gb.plotting.plot_window(
    d_window=reconstructed,
    ax=axes[3],
    title="Approchée dans $\mathcal{K}^\perp$"
)

reconstructed_k = gb.dual_window.approximate_window_from_k(
    d_test_window,
    alpha=alpha,
    beta=beta,
    basis_k=basis_k,
    ax_to_plot=axes[5],
    fig=fig,
    ax_phase=axes[4]
)


gb.plotting.plot_window(
    d_window=reconstructed_k,
    ax=axes[6],
    title="Approchée dans $\mathcal{K}$"
)



fig.set_figwidth(10)
fig.set_figheight(7)

plt.show()














