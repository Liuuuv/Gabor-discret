import numpy as np
from ..discretization.window import discretize_window

def hann(length: int, width: float):
    hann_window = lambda t: np.where(
        np.abs(t) <= .5 * width,
        1.0-0.5 * (1 - np.cos(2.0 * np.pi * t / width)),
        0.0
    )
    # hann_window = lambda t: -0.5 * (1 - np.cos(2.0 * np.pi * t))
    
    
    d_window = discretize_window(hann_window, length=length)
    # d_window /= np.linalg.norm(d_window)
    # print('AAAAAAAAAAAAA', np.linalg.norm(d_window))
    return d_window 




