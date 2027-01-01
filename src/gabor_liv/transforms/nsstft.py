import numpy as np
import matplotlib.pyplot as plt
import time


def construct_non_stationary_operator_matrix(d_windows: np.ndarray, betas:np.ndarray[int], alt_windows=None):
    #### THIS IS FOR M_{beta_k n} g_k
    assert len(d_windows) != 0, "The given array of d_windows is empty, I need it to be non-empty."
    if alt_windows is not None:
        assert len(alt_windows) != 0, "The given array of alt_windows is empty, I need it to be non-empty."
    
    print("construct_non_stationary_operator_matrix called")
    
    num_windows: int = len(d_windows)
    len_window = len(d_windows[0])
    betas_t = [len_window // beta for beta in betas]
    
    ## condition to be painless
    # print("non zeros entries: ", np.count_nonzero(d_windows[0] > 1e-7))
    # print("beta_t_0: ", betas_t[0])
    # print("We need d_n - c_n <= beta_t[n]")
    
    
    # beta_t = len_window // beta
    # alpha_t = len_window // alpha
    
    if alt_windows is None:
        alt_windows = d_windows
    
    
    matrix = np.zeros((len_window, len_window), dtype=np.complex128)
    
    # for r in range(num_windows):
    
    ## on construit les indices (i + d, d)
    for i in range(len_window): ## lignes
        for d in range(len_window): ## déplacement
            for r in range(num_windows):
                
                if i % betas_t[r] != 0:
                    continue
                j = int(i+d) % len_window
                k = int(d) % len_window
                matrix[j, k] += float(betas[r]) * np.conjugate(d_windows[r][k]) * alt_windows[r][j]
                
                ####### version pos_mod #######
                # matrix[int(j+d) % L, int(d) % L] = float(beta_t) * sum(
                #     np.conjugate(window[pos_mod(int(j+d)%L - alpha * n, L)]) * window[pos_mod(int(d)%L - alpha * n, L)]
                # )
                
        # else: # 0
        #     for d in range(L):
        #         matrix[int(j+d) % L, int(d) % L] = 0.0
    
    
    
    return matrix







# def nsstft(
#     signal: np.ndarray,
#     d_windows: np.ndarray,
#     alphas: np.ndarray = None,
# ):
#     ### T_{alpha_n k} g_n
#     print("Calcul de la NSSTFT...")
#     start_time = time.time()


#     L = len(signal)
#     beta_t = len(d_windows)

#     if alphas is None:
#         alphas = np.ones(L, dtype=int)
#     else:
#         alphas = np.asarray(alphas, dtype=int)


#     if np.any(L % alphas != 0):
#         raise ValueError("Chaque alpha_n doit diviser L.")

#     alpha_t = np.array([L // alpha for alpha in alphas])


#     result = []
#     for n in range(beta_t):
#         result.append([0 for k in range(alpha_t[n])])
#     result = np.array(result, dtype=np.complex128)
#     result = np.transpose(result)

#     for n in range(beta_t):
#         for k in range(alpha_t[n]):
#             scalar_product = 0.0 + 0.0j
#             for j in range(L):
#                 scalar_product += signal[j] * np.conjugate(d_windows[n][(j - alphas[n] * k) % L])
        
#             result[k, n] = scalar_product

#     result = np.array(result, dtype=np.complex128)
#     print(f"Fin NSSTFT, temps : {time.time() - start_time}s")

#     return result


def nsstft(
        signal: np.ndarray,
        d_windows: np.ndarray,
        alphas: np.ndarray = None,
    ):
    ## G(g, alpha) !!!!!!!!!
    print("Calcul de la NSSTFT...")
    start_time = time.time()

    L = len(signal)
    beta_t = len(d_windows)

    if alphas is None:
        alphas = np.ones(beta_t, dtype=int)
    else:
        alphas = np.asarray(alphas, dtype=int)

    if np.any(L % alphas != 0):
        raise ValueError("Chaque alpha_n doit diviser L.")

    alpha_t = L // alphas

    signal_fft = np.fft.fft(signal)

    result = np.zeros(
        (np.max(alpha_t), beta_t),
        dtype=np.complex128
    )

    for n in range(beta_t):

        window_fft = np.fft.fft(d_windows[n])

        correlation = np.fft.ifft(
            signal_fft * np.conjugate(window_fft)
        )

        result[:alpha_t[n], n] = correlation[
            np.arange(alpha_t[n]) * alphas[n]
        ]

    print(f"Fin NSSTFT, temps : {time.time() - start_time}s")

    return result



def naive_nsstft(
        signal: np.ndarray,
        d_windows: np.ndarray,
        alphas: np.ndarray = None,
    ):
    ### T_{alpha_n k} g_n
    print("Calcul de la NSSTFT...")
    start_time = time.time()


    L = len(signal)
    beta_t = len(d_windows)

    if alphas is None:
        alphas = np.ones(L, dtype=int)
    else:
        alphas = np.asarray(alphas, dtype=int)


    if np.any(L % alphas != 0):
        raise ValueError("Chaque alpha_n doit diviser L.")

    alpha_t = np.array([L // alpha for alpha in alphas])


    result = []
    for n in range(beta_t):
        result.append([0 for k in range(alpha_t[n])])
    result = np.array(result, dtype=np.complex128)
    result = np.transpose(result)

    for n in range(beta_t):
        for k in range(alpha_t[n]):
            scalar_product = 0.0 + 0.0j
            for j in range(L):
                scalar_product += signal[j] * np.conjugate(d_windows[n][(j - alphas[n] * k) % L])
        
            result[k, n] = scalar_product
    
    # result = np.zeros(
    #     (np.max(alpha_t), beta_t),
    #     dtype=np.complex128
    # )

    # j = np.arange(L)

    # for n in range(beta_t):
    #     k = np.arange(alpha_t[n])

    #     indices = (j[None, :] - alphas[n] * k[:, None]) % L

    #     result[:alpha_t[n], n] = np.sum(
    #         signal[None, :] * np.conjugate(d_windows[n][indices]),
    #         axis=1
    #     )

    result = np.array(result, dtype=np.complex128)
    print(f"Fin NSSTFT, temps : {time.time() - start_time}s")

    return result

def insstft_slow(
        coefs: np.ndarray,
        d_dual_windows: np.ndarray,
        alphas: np.ndarray = None,
    ):
    ## give me the full coefs, I sample myself :)
    ## G(g, alpha) !!!!!!!!!
    print("Calcul de la NSSTFT...")
    start_time = time.time()

    L = len(d_dual_windows[0])
    beta_t = len(d_dual_windows)

    alphas = np.asarray(alphas, dtype=int)

    if np.any(L % alphas != 0):
        raise ValueError("Chaque alpha_n doit diviser L.")

    reconstructed_signal = np.zeros(L, dtype=np.complex128)
    
    for j in range(L):
        
        for k in range(beta_t):
            for l in range(L // alphas[k]):
                reconstructed_signal[j] += coefs[alphas[k] * l, k] * d_dual_windows[k][(j - alphas[k] * l) % L]
    

    print(f"Fin NSSTFT, temps : {time.time() - start_time}s")

    return reconstructed_signal

def insstft(
        coefs: np.ndarray,
        d_dual_windows: np.ndarray,
        alphas: np.ndarray = None,
    ):
    ## give me the full coefs, I sample myself :)
    ## G(g, alpha) !!!!!!!!!
    print("Calcul de la NSSTFT...")
    start_time = time.time()

    L = len(d_dual_windows[0])
    beta_t = len(d_dual_windows)

    alphas = np.asarray(alphas, dtype=int)

    if np.any(L % alphas != 0):
        raise ValueError("Chaque alpha_n doit diviser L.")

    reconstructed_signal = np.zeros(L, dtype=np.complex128)
    
    for k in range(beta_t):
        alpha = alphas[k]
        M = L // alpha

        # Sous-échantillonnage des coefficients
        sampled_coefs = coefs[:L:alpha, k]

        # Contributions des translations de la fenêtre duale
        shifts = alpha * np.arange(M)

        shifted_windows = np.array([
            np.roll(d_dual_windows[k], shift)
            for shift in shifts
        ])

        reconstructed_signal += np.sum(
            sampled_coefs[:, None] * shifted_windows,
            axis=0
        )

    print(f"Fin NSSTFT, temps : {time.time() - start_time}s")

    return reconstructed_signal










