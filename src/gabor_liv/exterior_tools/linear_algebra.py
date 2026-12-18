import numpy as np



def scalar_product(signal1, signal2):
    return np.sum(np.conj(signal1) * signal2, dtype=np.complex128)

