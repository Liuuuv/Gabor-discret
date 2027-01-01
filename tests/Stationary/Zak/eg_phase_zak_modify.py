import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt




L = 1_500
alpha = 25
beta = 30
assert gb.verify_parameters(alpha, beta, L)
p,q = gb.compute_pq(alpha, beta, L)
assert (p, q) == (1, 2)

# sigma: float = 0.2
# d_window = gb.windows.gaussian(
#     sigma = sigma,
#     length = L
# )
d_window = gb.windows.hann(
    length = L,
    width=0.1
)
# d_window = gb.windows.constant(
#     length = L,
#     width=(.5 * beta / L)
# )
# d_window = gb.windows.bspline_window(
#     length = L,
#     support=0.025 * L,
#     order=0
# )

# d_window = gb.dual_window.compute_min_support_dual(d_window, alpha, beta)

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


# plt.plot(np.arange(0,L), mult)
# plt.show()


zak_coefs = gb.zak_transform(
    d_window=d_window,
    alpha=alpha
)


offset = 0 * alpha_t // 4

phase_add = np.zeros((alpha, alpha_t))
for j in range(alpha):
    for nu in range(alpha_t):
        # phase_add[j, nu] = - np.angle(zak_coefs[j, nu + offset]) / (2 * np.pi) 
        phase_add[j, nu] = j * .0005 + nu * 0.0 ## translation and modulation
        # phase_add[j, nu] = j ** 2 * .0001 + nu ** 2 * 0.4 ## 

new_zak = np.copy(zak_coefs)

for j in range(alpha):
    for nu in range(alpha_t):
        new_zak[j, nu] *= np.exp(2j * np.pi * phase_add[j, nu])
            

            

# print("zak_dual_canonique_essaie, zak_dual_canonique_essaie",zak_dual_canonique_essaie)

new_d_window = gb.zak_inverse(new_zak, alpha)

# gb.plotting.plot_complex_function_3d(new_d_window)



gb.plotting.plot_window(
    d_window=new_d_window,
    ax=axes[0],
    label="New window"
    # color = 'purple'
)

gb.plotting.plot_window(
    d_window=d_window,
    ax=axes[0],
    color='purple',
    label="window"
)

axes[0].legend()




fig.set_figwidth(10)
fig.set_figheight(7)


# fig = plt.figure(figsize=(16, 10))
# axes = [fig.add_subplot(*(1,1), 1, projection='3d')]

# gb.plotting.plot_zak_transform(
#     zak_coefs=new_zak,
#     ax=axes[0],
#     title="Zak transform"
# )


plt.show()



