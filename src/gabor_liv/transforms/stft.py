import numpy as np
import time

def stft(signal, d_window:np.ndarray, only_grid:bool=False, alpha: int = 1, beta: int = 1):
    """returns [
        [x, x, x, x, x],
        [x, x, x, x, x],
        [x, x, x, x, x],
    ]
    Like the time frequency plane, hence len(stft) = #frequencies, len(stft[0]) = #times

    Args:
        signal (_type_): _description_
        d_window (np.ndarray): _description_
        only_grid (bool, optional): _description_. Defaults to False.
        alpha (int, optional): _description_. Defaults to 1.
        beta (int, optional): _description_. Defaults to 1.

    Raises:
        ValueError: _description_

    Returns:
        _type_: _description_
    """
    print("Calcul de la FSTDFT...")
    start_time: float = time.time()
    
    
    L = len(signal)
    
    if not only_grid:
        # Toutes les positions temporelles (dense)
        x_indices = np.arange(L)
    else:
        # Sous-échantillonnage temporel
        x_indices = np.arange(0, L, alpha)
    
    # Construire la matrice des fenêtres translatées en une seule opération
    # indices[i, k] = (k - i) % L
    indices = (np.arange(L)[None, :] - x_indices[:, None]) % L
    window_matrix = d_window[indices]  # (L, L)
    
    if len(x_indices) == 0:
        print("ERREUR: x_indices est vide!")
        print(f"Vérification alpha={alpha}, L={L}")
        raise ValueError("x_indices est vide")
    
    # Multiplier signal par chaque fenêtre conjuguée, puis FFT sur chaque ligne
    windowed = signal[None, :] * np.conjugate(window_matrix)  # (L, L)
    result = np.fft.fft(windowed, axis=1)  # FFT sur chaque ligne
    result = result.T
    print(f"End calcul of FSTDFT, time {time.time() - start_time}s")
    return result




def istft(
        coefs:np.ndarray,
        d_dual_window:np.ndarray,
        alpha: int=1, 
        beta: int=1
    ):
    print("Reconstruction du signal")
    N = coefs.shape[0]
    
    
    k = np.arange(0, N, alpha)  # (N//alpha,)
    l = np.arange(0, N, beta)   # (N//beta,)
    n = np.arange(N)            # (N,)
    
    # dual_window[n - k] : (N, N//alpha)
    dw = d_dual_window[(n[:, None] - k[None, :]) % N]
    
    # exp : (N, N//beta)
    exp_matrix = np.exp(1j * 2 * np.pi * np.outer(n / N, l))
    
    # coefs[::beta, k] : (N//beta, N//alpha)
    c = coefs[::beta][:, k]  # (N//beta, N//alpha)
    
    # Pour chaque n: sum_k sum_l dw[n,k] * exp[n,l] * c[l_idx, k_idx]
    # = sum_k dw[n,k] * (exp[n,:] @ c[:,k])
    # exp_matrix @ c : (N, N//alpha)
    ec = exp_matrix @ c  # (N, N//alpha)
    
    # sum sur k
    reconstructed_signal = np.sum(dw * ec, axis=1, dtype=np.complex128)
    
    return reconstructed_signal



def construct_operator_matrix(window, alpha:int, beta:int, alt_window=None):
    len_window = len(window)
    beta_t = len_window // beta
    alpha_t = len_window // alpha
    
    if alt_window is None:
        alt_window = window
    
    matrix = np.zeros((len_window, len_window), dtype=np.complex128)
    for j in range(len_window): ## lignes
        if j % beta_t == 0:
            for d in range(len_window): ## déplacement
                n = np.arange(alpha_t)
                # matrix[int(j+d) % len_window, int(d) % len_window] = float(beta_t) * sum(
                #     np.conjugate(window[(int(j+d) - alpha * n) % len_window]) * alt_window[(int(d) - alpha * n) % len_window]
                # )
                matrix[int(j+d) % len_window, int(d) % len_window] = beta_t * np.sum(
                    np.conjugate(window[(int(d) - alpha * n) % len_window]) * alt_window[(int(j+d) - alpha * n) % len_window],
                    dtype=np.complex128
                )
                
                ####### version pos_mod #######
                # matrix[int(j+d) % L, int(d) % L] = float(beta_t) * sum(
                #     np.conjugate(window[pos_mod(int(j+d)%L - alpha * n, L)]) * window[pos_mod(int(d)%L - alpha * n, L)]
                # )
                
        # else: # 0
        #     for d in range(L):
        #         matrix[int(j+d) % L, int(d) % L] = 0.0
    
    # plt.figure()
    # plt.imshow(np.abs(matrix))
    # plt.title("runtime S")
    # plt.show()
    
    return matrix