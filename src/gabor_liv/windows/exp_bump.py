import numpy as np
from ..discretization.window import discretize_window

def exp_bump(length: int, width: float):
    exp_bump_window = lambda t: np.where(
        np.abs(t) <= .5 * width,
        np.exp(-1 / (1 - 4 * (t / width) ** 2)),
        0.0
    )
    # hann_window = lambda t: -0.5 * (1 - np.cos(2.0 * np.pi * t))
    
    
    d_window = discretize_window(exp_bump_window, length=length)
    # d_window /= np.linalg.norm(d_window)
    # print('AAAAAAAAAAAAA', np.linalg.norm(d_window))
    return d_window 




