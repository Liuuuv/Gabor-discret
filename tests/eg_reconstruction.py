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
    width=0.03
)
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


print('PAINLESS CASE IS NEEDED')

alpha_t: int = L // alpha

N_square = np.zeros(L)
for j in range(L):
    for k in range(alpha_t):
        N_square[j] += 2 * np.abs(d_window[(j - alpha * k) % L]) ** 2

print("Minimum N_square :", np.min(N_square))
print("Maximum N_square :", np.max(N_square))
print("Conditionnement :", np.max(N_square) / np.min(N_square))
if np.min(np.abs(N_square)) < 1e-8:
    assert 1 == 0, "NOT A FRAME"

# plt.plot(np.arange(0,L), N_square)
# plt.show()

ckj = np.zeros((L, alpha_t), dtype=np.complex128)
for j in range(L):
    for k in range(alpha_t):
        ckj[j, k] = d_window[j - alpha * k]

print("ckj ", ckj)

c = 2 * beta / L

lambda_coef = np.zeros(L, dtype=np.complex128)
m_list = np.zeros(L)
for j in range(L):
    
    ckj_support = np.flatnonzero(np.abs(ckj[j, :]) > 0)

    for k in range(len(ckj_support)):
        if ckj_support[k] >= alpha_t // 2:
            ckj_support[k] = ckj_support[k] - alpha_t
    
    if len(ckj_support) == 0:
        K_g = -1
        print('AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA')
        # assert 0 == 1
        continue
        

    # print(ckj_support)
    # print(L//2, alpha_t)
    
    if len(ckj_support) == 1 and ckj_support[0] == 0:
        K_g = 0
        lambda_coef[j] = c * (ckj[j, 0] / N_square[j]) / np.conj(ckj[j, 0])
        # lambda_coef[j] = 0
        continue
        
    
    min_index: int = np.min(ckj_support)
    max_index: int = np.max(ckj_support)
    if max_index + min_index < 0: ## case [-K, K-1]
        K_g: int = - min_index
        m_list[j] = -1
        lambda_coef[j] = (-1) ** (K_g + 1) * (c * ckj[j, K_g - 1] / N_square[j]) / np.conj(ckj[j, -K_g])
    elif max_index + min_index > 0: ## case [-K+1, K]
        K_g: int = max_index
        m_list[j] = 1
        lambda_coef[j] = (-1) ** (K_g + 1) * (c * ckj[j, -K_g + 1] / N_square[j]) / np.conj(ckj[j, K_g])
    else:
        print("c_K and c_-K are both not 0, THAT'S IMPOSSIBLE!!!")
        print("ckj_support ", ckj_support)
        assert 0 == 1



zak_coefs = gb.zak_transform(
    d_window=d_window,
    alpha=alpha
)
new_zak = zak_coefs.copy()

for j in range(alpha):
    for nu in range(alpha_t):
        new_zak[j, nu] = c * zak_coefs[j, nu] / N_square[j] + lambda_coef[j] * np.exp(2j * np.pi * nu * m_list[j] / alpha_t) * np.conj(zak_coefs[j, (nu + alpha_t // 2) % alpha_t])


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

