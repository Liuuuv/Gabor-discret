from .verifications import verify_parameters
from .transforms.stft import stft, istft

import numpy as np
import matplotlib.pyplot as plt



def get_reconstruction_error(
            signal: np.ndarray,
            alpha: int,
            beta: int,
            d_window: np.ndarray,
            d_dual_window: np.ndarray,
        ) -> float:
    
    verify_parameters(alpha, beta, len(signal))
    
    signal_stft = stft(
        signal=signal,
        d_window=d_window
    )
    
    reconstructed_signal = istft(
        coefs=signal_stft,
        d_dual_window=d_dual_window,
        alpha=alpha,
        beta=beta
    )
    
    # signal_norm_2: float = np.sqrt(np.sum(np.abs(signal) ** 2))
    signal_norm_inf: float = np.max(np.abs(signal))
    error_inf = np.max(np.abs(reconstructed_signal - signal)) / signal_norm_inf
    return error_inf
    