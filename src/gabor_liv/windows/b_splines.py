
import numpy as np
from scipy.interpolate import BSpline


def bspline_window(
    length: int,
    support: float,
    order: int = 3,
    normalize: bool = False
) -> np.ndarray:
    if order < 0:
        raise ValueError("order doit être positif")

    if support <= 0 or support >= length:
        raise ValueError("support doit être entre 0 et length")

    # support [-(order+1)/2, (order+1)/2]
    knots = np.arange(order + 2, dtype=float)
    spline = BSpline.basis_element(knots, extrapolate=False)

    
    n = np.arange(length)
    n = np.where(n <= length // 2, n, n - length)

    x = n * (order + 1) / support + (order + 1) / 2

    g = np.nan_to_num(spline(x), nan=0.0)

    if normalize:
        norm = np.linalg.norm(g)
        if norm > 0:
            g /= norm

    return g
