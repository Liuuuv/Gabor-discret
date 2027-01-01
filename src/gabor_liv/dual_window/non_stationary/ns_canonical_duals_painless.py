import numpy as np

def compute_ns_canonical_duals_painless(
        d_windows: np.ndarray,
        betas: np.ndarray
    ) -> np.ndarray:
    ## FOR G(g, betas) !!!!!
    
    alphat = len(d_windows)
    L = len(d_windows[0])
    
    d_dual_windows = []
    
    diagonal = np.zeros(L)
    for j in range(L):
        for l in range(alphat):
            diagonal[j] += (1 / betas[l]) * np.abs(d_windows[l][j]) ** 2
    
    for k in range(len(d_windows)):
        d_dual_window = d_windows[k] / diagonal
        d_dual_windows.append(d_dual_window)
    
    return d_dual_windows


