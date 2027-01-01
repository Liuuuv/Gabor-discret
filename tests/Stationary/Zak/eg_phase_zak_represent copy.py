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
#     support=0.1 * L,
#     order=2
# )

# d_window = gb.windows.hann(
#     length = L,
#     width=0.02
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

phase_add = np.zeros((alpha, alpha_t // 4 - 1))
for j in range(alpha):
    for nu in range(alpha_t // 4 - 1):
        # phase_add[j, nu] = -np.angle(zak_coefs[j, nu]) / (2 * np.pi)
        # phase_add[j, nu] = (nu + 1) ** -3 * 0.25
        phase_add[j, nu] = np.sin(2 * np.pi * nu * 1 / (alpha_t // 4 - 1))



new_zak = np.copy(zak_coefs)
for j in range(alpha):
    for nu in range(alpha_t // 4):
        if nu == 0:
            continue
        new_zak[j, nu] = zak_coefs[j, nu] * np.exp(2j * np.pi * phase_add[j, nu - 1])
    
    for nu in range(alpha_t // 4):
        if nu == 0:
            continue
        new_zak[j, nu + alpha_t // 4] = zak_coefs[j, nu + alpha_t // 4] * np.exp(2j * np.pi * -phase_add[j, - 1 - (nu - 1)])
        # if j == 0:
        #     print(nu + alpha_t // 4, - 1 - nu)
    
    for nu in range(alpha_t // 4):
        if nu == 0:
            continue
        new_zak[j, nu + alpha_t // 2] = zak_coefs[j, nu + alpha_t // 2] * np.exp(2j * np.pi * phase_add[j, nu - 1])
    
    for nu in range(alpha_t // 4):
        if nu == 0:
            continue
        # if j == 0:
        #     print(nu + 3 * alpha_t // 4, - 1 - nu)
        new_zak[j, nu + 3 * alpha_t // 4] = zak_coefs[j, nu + 3 * alpha_t // 4] * np.exp(2j * np.pi * -phase_add[j, - 1 - (nu - 1)])


        


# new_zak = np.copy(zak_coefs)

# for j in range(alpha):
#     for nu in range(alpha_t):

#         n = (nu + offset) % (alpha_t // 2)

#         if n < alpha_t // 4:
#             new_phase = phase_add[j, n]

#         elif n > alpha_t // 4:
#             new_phase = -phase_add[j, alpha_t // 2 - n]

#         else:
#             new_phase = 0

#         new_zak[j, nu] *= np.exp(2j * np.pi * new_phase)
            




# print(np.angle(new_zak[:,:15]))
# for arg in np.angle(new_zak[:,:15]):
#     print(arg)










            

# print("zak_dual_canonique_essaie, zak_dual_canonique_essaie",zak_dual_canonique_essaie)

new_d_window = gb.zak_inverse(new_zak, alpha)


gb.plotting.plot_window(
    d_window=new_d_window,
    ax=axes[0],
    title="Représentant réel"
    # color = 'purple'
)

gb.plotting.plot_window(
    d_window=d_window,
    ax=axes[0],
    color = 'purple'
)









fig.set_figwidth(10)
fig.set_figheight(7)


# fig = plt.figure(figsize=(16, 10))
# axes = [fig.add_subplot(*(1,1), 1, projection='3d')]

# gb.plotting.plot_zak_transform(
#     zak_coefs=new_zak,
#     ax=axes[0],
#     title="Zak transform"
# )







# fig, axes = gb.plotting.create_subplots(
#     shape=(1, 1)
# )

# gb.plotting.plot_window(
#     d_window=gb.dual_window.compute_dual_window(d_window, alpha, beta),
#     ax=axes[0],
#     color='purple'
# )

# gb.plotting.plot_window(
#     d_window=gb.dual_window.compute_dual_window(new_d_window, alpha, beta),
#     ax=axes[0],
#     color='green'
# )




plt.show()



