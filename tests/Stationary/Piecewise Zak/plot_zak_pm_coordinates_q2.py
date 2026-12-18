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
d_window = gb.windows.gaussian(
    sigma = sigma,
    length = L
)
d_window = gb.windows.hann(
    length = L,
    width=0.03
)
d_window = gb.windows.constant(
    length = L,
    width=0.03
)

support_size: int = gb.get_support_size(d_window)
print("support size", support_size)
print(L//beta)
print("Painless: ", support_size <= L/beta)

# d_window = np.zeros(L)
# d_window[28] = 1


fig, axes = gb.plotting.create_subplots(
    shape=(alpha//5, 5)
)
axes = axes.ravel()

# fig = plt.figure(figsize=(16, 10))
# axes = [fig.add_subplot(*(1,1), 1, projection='3d')]


zak_coefs = gb.zak_transform(
    d_window=d_window,
    alpha=alpha
)

alpha_t: int = L // alpha

print('hsape ', zak_coefs.shape)

for j in range(alpha):
    x_coordinates_real = []
    y_coordinates_real = []
    x_coordinates_imag = []
    y_coordinates_imag = []
    for nu in range(int(np.ceil(alpha_t / 2))):
    # for nu in range(alpha_t // 2):
        x_coordinates_real.append(np.real(zak_coefs[j, nu]))
        y_coordinates_real.append(np.real(zak_coefs[j, (nu + alpha_t // 2) % alpha_t]))
        x_coordinates_imag.append(np.imag(zak_coefs[j, nu]))
        y_coordinates_imag.append(np.imag(zak_coefs[j, (nu + alpha_t // 2) % alpha_t]))

    axes[j].scatter(x_coordinates_real, y_coordinates_real, marker='+')
    axes[j].scatter(x_coordinates_real, x_coordinates_real, color='red',  marker='+')
    axes[j].grid()
    axes[j].set_title(f"j={j}")
    
    # x = np.array(x_coordinates_real)
    # y = np.array(y_coordinates_real)

    # points = axes[j].scatter(
    #     x, y,
    #     c=np.arange(len(x)),
    #     cmap="viridis"
    # )

    # axes[j].plot(x, y, color="gray", alpha=0.4)

    # fig.colorbar(points, ax=axes[j], label="nu")
    
fig.suptitle(f"$\sigma$={sigma}")



fig.set_figwidth(10)
fig.set_figheight(7)


plt.show()
# plt.show(block=False)
