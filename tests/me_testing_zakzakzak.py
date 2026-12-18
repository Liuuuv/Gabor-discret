import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt

########### CHANGE HERE ###########
CASE_NUMBER = 1

## set this to true to normalize all the windows by their sup norm (for better visualization).
ALL_WINDOW_NORMALIZED = False
ALL_WINDOW_NORMALIZED = True

## set this to true to plot the window. Recommended to use with ALL_WINDOW_NORMALIZED.
PLOT_WINDOW = False
# PLOT_WINDOW = True
########### END CHANGE HERE #######

assert CASE_NUMBER >= 0 and CASE_NUMBER <= 3


# L = 1_500
# alpha = 25
# beta = 30
L = 1_500
alpha = 150
beta = 5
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


match CASE_NUMBER:
    case 0:
        d_window = gb.windows.blackman(
            length = L,
            width=0.19
        )
    case 1:
        d_window = gb.windows.hann(
            length = L,
            width=0.2
        )
    case 2:
        d_window = gb.windows.constant(
            length = L,
            width=(.5 * beta / L)
        )
    case 3:
        d_window = gb.windows.bspline_window(
            length=L,
            support=0.19 * L,
            order=1,
        )



support_size: int = gb.get_support_size(d_window)
print("support size of the window", support_size)
print(L//beta)
print("Painless: ", support_size <= L/beta)



fig, axes = gb.plotting.create_subplots(
    shape=(1, 1)
)


alternate_dual = gb.dual_window.compute_min_support_dual(d_window, alpha, beta)


gb.plotting.plot_window(
    d_window=alternate_dual if not ALL_WINDOW_NORMALIZED else alternate_dual / np.max(np.abs(alternate_dual)),
    ax=axes[0],
        color='blue',
    label="Alternate dual",
    # scatter=True,
    title="All windows are normalized ($||\cdot||_{+\infty}$)" if ALL_WINDOW_NORMALIZED else ""
)

canonical_dual = gb.dual_window.compute_dual_window(d_window, alpha, beta)

gb.plotting.plot_window(
    d_window=canonical_dual if not ALL_WINDOW_NORMALIZED else canonical_dual / np.max(np.abs(canonical_dual)),
    ax=axes[0],
    color='black',
    label="Canonical dual",
    linestyle='--',
)

if PLOT_WINDOW:
    gb.plotting.plot_window(
        d_window=d_window if not ALL_WINDOW_NORMALIZED else d_window / np.max(np.abs(d_window)),
        ax=axes[0],
        color='green',
        label="Window",
        linestyle=':'
    )

alternate_dual[np.where(np.abs(alternate_dual) < 1e-13)] = 0.0
print("Painless: ", support_size <= L/beta)
print("support size of the alternate dual", gb.get_support_size(alternate_dual))


canonical_of_alternate_dual = gb.dual_window.compute_dual_window(alternate_dual, alpha, beta)
gb.plotting.plot_window(
    d_window=canonical_of_alternate_dual if not ALL_WINDOW_NORMALIZED else canonical_of_alternate_dual / np.max(np.abs(canonical_of_alternate_dual)),
    ax=axes[0],
    color='purple',
    label="Canonical dual of the alternate",
    linestyle='-.',
)

alternate_alternate = gb.dual_window.compute_min_support_dual(alternate_dual, alpha, beta)
gb.plotting.plot_window(
    d_window=canonical_of_alternate_dual if not ALL_WINDOW_NORMALIZED else canonical_of_alternate_dual / np.max(np.abs(canonical_of_alternate_dual)),
    ax=axes[0],
    color='cyan',
    label="Min support dual of the alternate",
    linestyle=':',
)









def report(name, gamma):
    alpha_t = L // alpha
    # borne du frame dual (cas painless-like, diagonal en j)
    Nd = np.array([sum(abs(gamma[(j - alpha*k) % L])**2 for k in range(alpha_t)) for j in range(L)])
    print(name)
    print("support:", np.count_nonzero(np.abs(gamma) > 1e-12))
    print("|| ||_2:", np.linalg.norm(gamma))
    print("|| ||_inf:", np.max(np.abs(gamma)))
    print("conditionnement:", Nd.max() / Nd.min())

report("alternate dual", alternate_dual)
report("canonical dual", canonical_dual)
report("window", d_window)
report("canonical dual of the alternate", canonical_of_alternate_dual)
report("alternate of the alternate", alternate_alternate)



fig.set_figwidth(10)
fig.set_figheight(7)
fig.tight_layout()





fig, axes = gb.plotting.create_subplots(
    shape=(2, 1)
)
alpha_t = L // alpha


Nd = np.array([sum(abs(d_window[(j - alpha*k) % L])**2 for k in range(alpha_t)) for j in range(L)])
axes[0].plot(np.arange(L), Nd)


Nd = np.array([sum(abs(alternate_dual[(j - alpha*k) % L])**2 for k in range(alpha_t)) for j in range(L)])
axes[1].plot(np.arange(L), Nd)





plt.show()

