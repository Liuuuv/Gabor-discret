import numpy as np



def scalar_product(signal1: np.ndarray, signal2: np.ndarray) -> float:
    return np.sum(np.conj(signal1, dtype=np.complex128) * signal2, dtype=np.complex128)

def norm_squared(vector: np.ndarray) -> float:
    return np.sum(np.abs(vector) ** 2)

def norm(vector: np.ndarray) -> float:
    return np.sqrt(norm_squared(vector))

