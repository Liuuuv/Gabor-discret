import numpy as np
from ..discretization.window import discretize_window

def gaussian(sigma: float, length: int):
    assert sigma > 0
    # return lambda t: np.exp(-np.pi*(t/sigma)**2) * (2**0.25 * sigma)
    gaussian_func = lambda t: np.exp(-np.pi*(t/sigma)**2)
    # return lambda t: np.exp(-np.pi*(t/sigma)**2) * (2 ** 0.25 / (sigma ** 0.5))
    
    
    d_window = discretize_window(gaussian_func, length=length)
    # d_window /= np.linalg.norm(d_window)
    # print('AAAAAAAAAAAAA', np.linalg.norm(d_window))
    return d_window 




