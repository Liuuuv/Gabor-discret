import gabor_liv as gb

import numpy as np
import matplotlib.pyplot as plt


L = 500
d_window = gb.windows.gaussian(
    sigma = 0.2,
    length = L
)


alpha = 25
beta = 10
assert gb.verify_parameters(alpha, beta, L)

matrix = gb.construct_operator_matrix(
    window=d_window,
    alpha=alpha,
    beta=beta
)

fig, axes = gb.plotting.create_subplots(
    shape=(1,1)
)


axes[0].imshow(np.abs(matrix))
axes[0].set_title("runtime S")

fig.set_figwidth(10)
fig.set_figheight(7)

plt.show()





