import numpy as np

from ..transforms.stft import construct_operator_matrix





def construct_circulant(matrix, alpha:int, beta:int, mean: bool = False): ## pour S walnut
    # circ = []
    # for s in range(alpha_t):
    #     # circ.append(matrix[s * alpha:(s+1) * alpha, s * alpha:(s+1) * alpha])
    #     circ.append(matrix[0:alpha, s * alpha:(s+1) * alpha])
    # return circ
    
    # return np.array(circ)
    len_window = len(matrix[0])
    alpha_t = len_window // alpha
    if not mean:
       return matrix[0:alpha].reshape(alpha, alpha_t, alpha).transpose(1, 0, 2).astype(np.complex128)
    else:
        circ = np.zeros((alpha_t, alpha, alpha), dtype=np.complex128)
        for s in range(alpha_t):
            for i in range(alpha_t):
                circ[s] += matrix[i * alpha:(i+1) * alpha, ((i+s) % alpha_t) * alpha:((i+s) % alpha_t + 1) * alpha]
            circ[s] /= alpha_t
        return circ


def circlulant_ft(C: np.ndarray):
    print("Calcul de la FT d'une circulante")
    # C_fourier = []
    # N = len(C)
    # for r in range(N):
    #     matrix = np.zeros_like(C[r])
    #     for s in range(N):
    #         matrix += np.exp((-1j * 2 * np.pi / N) * s * r) * C[s]
    #     C_fourier.append(matrix)
    # return np.array(C_fourier)

    return np.fft.fft(C, axis=0)

def circlulant_ift(C: np.ndarray):
    # print("Calcul de la IFT d'une circulante")
    # C_fourier = []
    # N = len(C)
    # for r in range(N):
    #     matrix = np.zeros_like(C[r])
    #     for s in range(N):
    #         matrix += np.exp((1j * 2 * np.pi / N) * s * r) * C[s]
    #     C_fourier.append(matrix)
    # return np.array(C_fourier)
    return np.fft.ifft(C, axis=0) * len(C)

def circulant_inverse(C: np.ndarray, alpha:int, beta:int):
    print("Calcul d'une circulante inverse")
    # len_window = len(C[0])
    # alpha_t = len_window // alpha
    alpha_t = C.shape[0]
    
    print("shape circulant_inverse ", C.shape)
    
    # inv = []
    # C_fourier = circlulant_ft(C)
    # for r in range(len(C)):
    #     matrix = np.zeros_like(C[r])
    #     matrix += (1 / alpha_t) * np.sum(circlulant_ift(np.linalg.inv(C_fourier)))
    #     inv.append(matrix)
    # return np.array(inv)
    
    # 1. FT de la circulante -> blocs diagonaux A_hat_r
    C_fourier = circlulant_ft(C)  # shape: (alpha_t, alpha, alpha)
    
    # 2. Inverser chaque bloc A_hat_r
    C_fourier_inv = np.linalg.inv(C_fourier.astype(np.complex128))  # shape: (alpha_t, alpha, alpha)
    
    # 3. IFT sur les blocs inversés -> B_r
    # circlulant_ift retourne ifft * N, donc on divise par alpha_t
    B = circlulant_ift(C_fourier_inv) / float(alpha_t) # shape: (alpha_t, alpha, alpha)
    # B = circlulant_ift(C_fourier_inv) # shape: (alpha_t, alpha, alpha)
    
    return B


def construct_matrix_from_circulant(C: np.ndarray, alpha:int, beta:int, length:int):
    print("Reconstruction de la matrice depuis la circulante")
    alpha_t = length // alpha
    matrix = np.zeros((length, length), dtype=np.complex128)
    for i in range(alpha_t):
        for j in range(alpha_t):
            # Le bloc (i,j) d'une matrice circulante par blocs est C[(j-i) % alpha_t]
            matrix[i * alpha:(i+1) * alpha, j * alpha:(j+1) * alpha] = C[abs(j - i) % alpha_t]
    return matrix


def compute_dual_window_invert(d_window:np.ndarray, alpha:int, beta:int):
    """Computes the canonical dual window by inverting the Gabor operator. It is slow.

    Args:
        d_window (np.ndarray): _description_
        alpha (int): _description_
        beta (int): _description_
    """
    print("Calcul de la fenêtre duale canonique")
    
    S = construct_operator_matrix(window=d_window, alpha=alpha, beta=beta)
    print("S shape", S.shape)
    
    S_inv = np.linalg.inv(S)
    caninical_dual_window = np.matmul(S_inv, d_window)
    return caninical_dual_window


def compute_dual_window(d_window:np.ndarray, alpha:int, beta:int):
    
    print("Calcul de la fenêtre duale canonique")
    
    S = construct_operator_matrix(window=d_window, alpha=alpha, beta=beta)
    print("S shape", S.shape)
    
    S_circ = construct_circulant(S, alpha=alpha, beta=beta, mean=False)
    print("shape S_circ ", S_circ.shape)
    S_inv_circ = circulant_inverse(S_circ, alpha=alpha, beta=beta)
    
    len_window = len(d_window)
    S_inv = construct_matrix_from_circulant(S_inv_circ, alpha=alpha, beta=beta, length=len_window)
    
    # d_window = window(np.arange(L))
    
    dual_window = np.matmul(S_inv, d_window)
    return dual_window