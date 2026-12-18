import numpy as np
from ..discretization.window import discretize_window

def constant(length: int, width: float):
    constant_window = lambda t: np.where(
        np.abs(t) <= .5 * width,
        1.0,
        0.0
    )
    
    
    d_window = discretize_window(constant_window, length=length)
    # d_window /= np.linalg.norm(d_window)
    # print('AAAAAAAAAAAAA', np.linalg.norm(d_window))
    return d_window 




