import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import scipy
from signal_test import signal_test, plot_time_frequencies_reference
from tools import*
from config import*
from base_import import*
from plot_window import plot_window

## matrice circulante: [A_i] où A_i: np.ndarray


do_plot_windows: bool = False
do_plot_walnut_matrix: bool = True
do_plot_fourier_circulant: bool = True



def construct_operator_matrix(window, alt_window=None, alpha=alpha, beta=beta):
    len_window = len(window)
    beta_t = len_window//beta
    alpha_t = len_window//alpha
    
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


# def construct_operator_matrix(window, alt_window=None, alpha=alpha, beta=beta):
#     beta_t = L // beta
#     alpha_t = L // alpha
    
#     if alt_window is None:
#         alt_window = window
    
#     matrix = np.zeros((L, L), dtype=np.complex128)
#     for j in range(L):
#         if j % beta_t == 0:
#             for d in range(L):
#                 n = np.arange(alpha_t)
#                 idx_row = int(j + d) % L
#                 idx_col = int(d) % L
#                 matrix[idx_row, idx_col] = float(beta_t) * np.sum(
#                     np.conjugate(window[(idx_row - alpha * n) % L]) 
#                     * alt_window[(idx_col - alpha * n) % L]
#                 )
    
#     return matrix


def construct_circulant(matrix, mean: bool = False): ## pour S walnut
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

def circulant_inverse(C: np.ndarray):
    print("Calcul d'une circulante inverse")
    len_window = len(C[0])
    alpha_t = len_window // alpha
    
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
    C_fourier_inv = np.linalg.inv(C_fourier)  # shape: (alpha_t, alpha, alpha)
    
    # 3. IFT sur les blocs inversés -> B_r
    # circlulant_ift retourne ifft * N, donc on divise par alpha_t
    B = circlulant_ift(C_fourier_inv) / alpha_t  # shape: (alpha_t, alpha, alpha)
    # B = circlulant_ift(C_fourier_inv) # shape: (alpha_t, alpha, alpha)
    
    return B


def construct_matrix_from_circulant(C: np.ndarray, length = L):
    print("Reconstruction de la matrice depuis la circulante")
    alpha_t = length // alpha
    matrix = np.zeros((length, length), dtype=np.complex128)
    for i in range(alpha_t):
        for j in range(alpha_t):
            # Le bloc (i,j) d'une matrice circulante par blocs est C[(j-i) % alpha_t]
            matrix[i * alpha:(i+1) * alpha, j * alpha:(j+1) * alpha] = C[abs(j - i) % alpha_t]
    return matrix





def compute_dual_window_slow(window, alpha=alpha, beta=beta):
    print("Calcul de la fenêtre duale canonique")
    
    S = construct_operator_matrix(d_window, alpha=alpha,beta=beta)
    # eigenvalues, eigenvectors = np.linalg.eig(S)
    # eigenvalues = np.real(eigenvalues)
    # print(f"valeurs propres de S: max: {np.max(eigenvalues)}, min: {np.min(eigenvalues)}")
    # print(f"conditionnement de S:", np.linalg.cond(S))
    S_inv = np.linalg.inv(S)
    # d_window = window(np.arange(L))
    
    dual_window = np.matmul(S_inv, d_window)
    return dual_window

def compute_dual_window(window, alpha=alpha, beta=beta):
    print("Calcul de la fenêtre duale canonique")
    
    S = construct_operator_matrix(window=window)
    print("S shape", S.shape)
    
    S_circ = construct_circulant(S, mean=False)
    print("shape S_circ ", S_circ.shape)
    S_inv_circ = circulant_inverse(S_circ)
    
    len_window = len(window)
    S_inv = construct_matrix_from_circulant(S_inv_circ, length=len_window)
    
    # d_window = window(np.arange(L))
    
    dual_window = np.matmul(S_inv, window)
    return dual_window

def compute_tight_frame_slow(d_window, alpha=alpha, beta=beta, S=None):
    if S is None:
        S = construct_operator_matrix(d_window, alpha=alpha, beta=beta)
    
    
    eigenvalues, eigenvectors = np.linalg.eig(S)
    
    eigenvalues = np.real(eigenvalues)
    if min(eigenvalues) <= 0.0:
        print("VALEURS PROPRES NEGATIVES OU NULLES !!!!!", min(eigenvalues))
        mask = (eigenvalues < 0)
        eigenvalues[mask] = 10e-8
    # print(np.sort(eigenvalues))
    
    diagonal_matrix = np.diag(1/np.sqrt(eigenvalues))
    Smdemi = eigenvectors @ diagonal_matrix @ np.linalg.inv(eigenvectors)
    
    d_window_mdemi = Smdemi @ d_window
    
    S_tight = construct_operator_matrix(d_window_mdemi, alpha=alpha, beta=beta)
    
    # eigenvalues, eigenvectors = np.linalg.eig(S_tight)
    # eigenvalues = np.real(eigenvalues)
    # print(np.sort(eigenvalues))
    
    return S_tight, d_window_mdemi

## cas alpha = 1
# sigma = 50
# window = gaussian(sigma)

# window = lambda t: window_(t - L/2)








def plot_complex_curve(curve_, ax, fig, color):
    # plt.figure().add_subplot(projection='3d')
    
    curve = curve_.copy()
    curve[:L//2] = curve_[L//2:]
    curve[L//2:] = curve_[:L//2]
    
    # pos = ax.get_position()
    # ax.remove()
    
    # # Crée un nouvel axe 3D
    # ax_3d = fig.add_axes(pos, projection='3d')
    
    curve /= np.max(np.abs(curve))
    
    ax.plot(np.real(curve), np.linspace(-0.5,0.5,L), np.imag(curve), color=color, linewidth=0.7)
    ax.set_title("bonjour")
    ax.set_ylabel("Progression")
    ax.set_xlabel("Partie Réelle")
    ax.set_zlabel("Partie Imaginaire")




if __name__ == "__main__":
    
    
    ########## B/A ###########
    # num=10
    # range_sigma = np.linspace(0.05, 0.5, num)
    # eigs = np.zeros(num)
    # for i, sigma in enumerate(range_sigma):
    #     print("i=",i)
    #     window = gaussian(sigma)
    #     d_window = discretize_window(window)
    #     S = construct_operator_matrix(d_window, alpha=alpha, beta=beta)
        
    #     eigenvalues, eigenvectors = np.linalg.eig(S)
        
    #     eigenvalues = np.real(eigenvalues)
    #     # print(np.sort(eigenvalues))
        
    #     diagonal_matrix = np.diag(1/np.sqrt(eigenvalues))
    #     Smdemi = eigenvectors @ diagonal_matrix @ np.linalg.inv(eigenvectors)
        
    #     d_window_mdemi = Smdemi @ d_window
        
    #     Stight = construct_operator_matrix(d_window_mdemi, alpha=alpha, beta=beta)
    #     eigenvalues, eigenvectors = np.linalg.eig(Stight)
        
    #     # eigenvalues, eigenvectors = np.linalg.eig(S)
        
    #     eigenvalues = np.real(eigenvalues)
    #     eigs[i] = np.max(eigenvalues)/np.min(eigenvalues)
    # plt.plot(range_sigma, eigs)
    # plt.grid()
    # plt.show()
    ########## B/A ###########
    
    ########## CONDITIONNEMENT ##########
    # num = 40
    # cond = np.zeros(num)
    # sigmas = np.linspace(0.02, 0.4, num)
    # for i, sigma in enumerate(sigmas):
    #     print("i=", i)
        
    #     window = gaussian(sigma)
    #     d_window_ = discretize_window(window)
    #     S = construct_operator_matrix(d_window_, alpha, beta)
    #     # eigenvalues, eigenvectors = np.linalg.eig(S)
    #     # eigenvalues = np.real(eigenvalues)
    #     # print(f"valeurs propres de S: max: {np.max(eigenvalues)}, min: {np.min(eigenvalues)}")
    #     # print(f"conditionnement de S:", np.linalg.cond(S))
    #     cond[i] = np.linalg.cond(S)
    
    # plt.plot(sigmas, cond)
    # plt.yscale("log")
    # plt.grid()
    # plt.show()
    ########## CONDITIONNEMENT ##########
    
    
    
    
    
    
    
    
   
    
    
    ##################### CUSTOM VARIABLES BEGIN #####################
    ## if not declared here, uses the config.py values
    # alpha: int = 2
    # beta: int = 250
    
    # sigma = 0.1
    # window = gaussian(sigma)
    # # window = lambda t: window_(t) * np.sin(2 * np.pi * 100 * t)2
    # # window = lambda t: window_(t - L//2)
    # d_window = discretize_window(window)
    ##################### CUSTOM VARIABLES END #####################
    
    
    
    S = construct_operator_matrix(d_window, alpha=alpha, beta=beta)
    if do_plot_windows:
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        plot_window(d_window, ax=axes[0], label="Fenêtre (partie réelle/imag en bleu/rouge resp.)")
        # plot_window(compute_dual_window(d_window), ax=axes[1])
        # plt.show()
            
        
        
        S_inv = np.linalg.inv(S)
        dual_window = np.matmul(S_inv, d_window)
        plot_window(dual_window, ax=axes[1], label="Fenêtre duale canonique (partie réelle/imag en bleu/rouge resp.)")
        
        
        S_tight, d_window_mdemi = compute_tight_frame_slow(d_window=d_window, alpha=alpha, beta=beta, S=S)
        plot_window(d_window_mdemi, ax=axes[2], label="Fenêtre serrée canonique")
    
    
    if do_plot_walnut_matrix:
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        im = ax2.imshow(np.abs(S), cmap='viridis', aspect='auto')
        ax2.set_title("S_g sous représentation de Walnut")
        plt.colorbar(im, ax=ax2)
    
    
    
    Scirc = construct_circulant(S)
    print("size S", np.shape(Scirc))
    S_ft = circlulant_ft(Scirc)
    print("size", np.shape(S_ft))
    for i in range(len(S_ft)):
        for j in range(len(S_ft[i])):
            if S_ft[i][j,j] == 0.0:
                print(f"PAS INVERSIBLE AAAAAAAAAA {i}-ème matrice, coef {j,j}")
                break
    
    
    if do_plot_fourier_circulant:
        fig2, axes2 = plt.subplots(len(Scirc)//2+1, 1, figsize=(14, 8))
        axes2[0].set_title("Fourier")
        for i in range(len(S_ft)//2+1):
            im = axes2[i].imshow(np.abs(S_ft[i]), cmap='viridis', aspect='auto')
            
            plt.colorbar(im, ax=axes2[i])
    
    
        

    
    
        
    # # eigenvalues, eigenvectors = np.linalg.eig(S)
    # # eigenvalues = np.sort(eigenvalues)
    # # print(np.real(eigenvalues))
    
    
    # ## eigenvectors
    # # fig, axes3 = plt.subplots(num, 1, figsize=(14, 10))
    # # for i, vec in enumerate(eigenvectors):
    # #     # if i>=num:
    # #     #     break
    # #     plot_window(vec, ax=axes3[i], label="")
    # #     # plot_window(vec, ax=axes3[i], label=eigenvalues[i])
    
    
    
    # fig2, ax2 = plt.subplots(figsize=(8, 6))
    # im = ax2.imshow(np.abs(S_tight), cmap='viridis', aspect='auto')
    # ax2.set_title("S_g^{-1/2} sous représentation de Walnut")
    # plt.colorbar(im, ax=ax2)
    
    
    # # ax3d = fig.add_subplot(111, projection='3d')
    # # plot_complex_curve(d_window, ax=ax3d, fig=fig, color='blue')
    # # plot_complex_curve(d_window_mdemi, ax=ax3d, fig=fig, color='red')
    # # plot_complex_curve(dual_window, ax=ax3d, fig=fig, color='green')
    
    
    
    # print("||g||*||gamma|| =", np.sqrt(np.sum(abs(dual_window)**2) * np.sum(abs(d_window)**2)), ">=", (alpha*beta/L), "= (alpha*beta)/L")
    
    plt.show()




