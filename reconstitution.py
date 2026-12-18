import librosa
import matplotlib.pyplot as plt
import numpy as np
import scipy
from signal_test import signal_test, plot_time_frequencies_reference

from dual_frame import compute_dual_window
from zak import compute_alternate_dual_window, zak_transform, dual_dir_base_vec
from base_orth import approximate_window_from_dual_dir
from base_orth import build_xi


from tools import*
from config import*
from base_import import*
from plot_window import *

# min_time = 0.0
# max_time = 1.0
# duration = max_time - min_time


# # Charger le fichier MP3w
# # chemin_fichier = "TERTrace/python/bad_apple_loop.mp3"
# # chemin_fichier = "TERTrace/python/kawaki_wo_ameku.mp3"
# chemin_fichier = "TERTrace/python/kawaki_wo_ameku_piano.mp3"
# # signal, sr = librosa.load(chemin_fichier, sr=None)
# # signal, sr = librosa.load(chemin_fichier, sr=500)


# signal, sr = signal_test, len(signal_test) # ref

# # time = np.arange(min_time, max_time, 1/sr)
# # signal = np.sin(2 * np.pi * 200 * time)

# signal = signal[int(sr * min_time):int(sr * max_time)]

# L = len(signal)





def ft(signal):
    L = len(signal) # nombre d'échantillons
    n = np.arange(L) # indices (somme sur n)
    result = np.zeros(L, dtype=np.complex128)
    for k in range(L):
        result[k] = np.sum(signal * np.exp(-2j * np.pi * k * n / L))
    return result


# def reconstruct_signal(coefs, window, dual_window = None, alpha: int=1, beta: int=1):
#     print("Reconstruction du signal")
#     N = coefs.shape[0]
#     reconstructed_signal = np.zeros(N, dtype=np.complex128)
#     if dual_window is None:
#         dual_window = window
#     for n in range(N):
#         for k in np.arange(0, N, alpha):
#             l = np.arange(0, N, beta)
#             tm_dual = dual_window[n - k] * np.exp(1j * 2 * np.pi * (n/N) * l)
#             reconstructed_signal[n] += np.sum(tm_dual * coefs[::beta,k], dtype=np.complex128)
#     return reconstructed_signal

def reconstruct_signal(coefs, window, dual_window=None, alpha: int=1, beta: int=1):
    print("Reconstruction du signal")
    N = coefs.shape[0]
    if dual_window is None:
        dual_window = window
    
    k = np.arange(0, N, alpha)  # (N//alpha,)
    l = np.arange(0, N, beta)   # (N//beta,)
    n = np.arange(N)            # (N,)
    
    # dual_window[n - k] : (N, N//alpha)
    dw = dual_window[(n[:, None] - k[None, :]) % N]
    
    # exp : (N, N//beta)
    exp_matrix = np.exp(1j * 2 * np.pi * np.outer(n / N, l))
    
    # coefs[::beta, k] : (N//beta, N//alpha)
    c = coefs[::beta][:, k]  # (N//beta, N//alpha)
    
    # Pour chaque n: sum_k sum_l dw[n,k] * exp[n,l] * c[l_idx, k_idx]
    # = sum_k dw[n,k] * (exp[n,:] @ c[:,k])
    # exp_matrix @ c : (N, N//alpha)
    ec = exp_matrix @ c  # (N, N//alpha)
    
    # sum sur k
    reconstructed_signal = np.sum(dw * ec, axis=1)
    
    return reconstructed_signal


def plot_dft(signal, ax_index, module_only = False):
    print("Calcul de la DFT...")
    freq = np.linspace(0, sr//2, len(signal)//2)
    ft_signal = ft(signal)[:sr//2]
    if module_only:
        axes[ax_index].plot(freq, np.abs(ft_signal), color='blue', alpha=0.7, linewidth=0.5)
    else:
        axes[ax_index].plot(freq, np.imag(ft_signal), color='red', alpha=0.7, linewidth=0.5)
        axes[ax_index].plot(freq, np.real(ft_signal), color='blue', alpha=0.7, linewidth=0.5)
    axes[ax_index].set_xscale('log')
    axes[ax_index].set_title("DFT")
    axes[ax_index].set_xlabel("Fréquence")
    if module_only:
        axes[ax_index].set_ylabel("Module")
    else:
        axes[ax_index].set_ylabel("Partie réelle/imaginaire (bleu, rouge resp.)")


# def plot_fft(signal, ax_index, module_only = False):
#     print("Calcul de la FFT...")
#     freq = np.linspace(0, sr//2, len(signal)//2)
#     ft_signal = fft(signal)[:sr//2]
#     if module_only:
#         axes[ax_index].plot(freq, np.abs(ft_signal), color='blue', alpha=0.7, linewidth=0.5)
#     else:
#         axes[ax_index].plot(freq, np.imag(ft_signal), color='red', alpha=0.7, linewidth=0.5)
#         axes[ax_index].plot(freq, np.real(ft_signal), color='blue', alpha=0.7, linewidth=0.5)
#     axes[ax_index].set_xscale('log')
#     axes[ax_index].set_title("FFT")
#     axes[ax_index].set_xlabel("Fréquence")
#     axes[ax_index].grid(True, alpha=0.3)
#     if module_only:
#         axes[ax_index].set_ylabel("Module")
#     else:
#         axes[ax_index].set_ylabel("Partie réelle/imaginaire (bleu, rouge resp.)")




def plot_scipy_fstdft(signal, ax_index, window=None): ## SCIPY
    print("Calcul de la FSTDFT (scipy)...")
    N = len(signal)
    if window:
        window_array = window(np.linspace(0,1,N))
        f, t, result = scipy.signal.stft(signal, fs=sr, window=window_array, nperseg=N, noverlap=128)
    else:
        f, t, result = scipy.signal.stft(signal, fs=sr, window='hann', nperseg=256, noverlap=128)
    # result = result[:sr//2,:]
    result = np.abs(result)
    result /= np.max(result)
    
    result[result < 0.3] = 0
    nonzero_y, nonzero_x = np.nonzero(result)
    
    if len(nonzero_y) == 0:
        return 0  # Tout est nul, seuil à 0
    
    last_nonzero_y = np.max(nonzero_y)
    # result = result[:last_nonzero_y + 1,:]
    
    
    freq = np.linspace(0, sr//2, len(signal)//2)
    temps = np.arange(len(signal)) / sr
    # f = f[:last_nonzero_y + 1]
    axes[ax_index].pcolormesh(t, f, result, shading='gouraud')
    # axes[ax_index].set_yscale('log')
    axes[ax_index].set_title("Spectrogramme d'une FSTDFT, normalisé (norme sup) (scipy)")
    axes[ax_index].set_ylabel('Hz')
    axes[ax_index].set_xlabel('Progression')
    axes[ax_index].set_ylim(0, last_nonzero_y + 1)


# def plot_window(d_window, ax_index, label=""):
#     window_vis = d_window.copy()
#     window_vis[:L//2] = d_window[L//2:]
#     window_vis[L//2:] = d_window[:L//2]
    
#     axes[ax_index].plot(np.linspace(-0.5,0.5,L), np.real(window_vis), color='blue', alpha=0.7, linewidth=0.7)
#     imag = np.imag(window_vis)
#     if (imag > 0.0).any():
#         axes[ax_index].plot(np.linspace(-0.5,0.5,L), np.imag(window_vis), color='red', alpha=0.7, linewidth=0.7)
#     # axes[ax_index].set_xlabel("Progression")
#     # axes[ax_index].set_ylabel("Amplitude")
#     axes[ax_index].grid(True, alpha=0.3)
#     axes[ax_index].margins(0, x=None, y=None, tight=True)
    
    
#     # axes[ax_index].plot(np.linspace(-0.5,0.5,L), discretize_window(window, True))
#     axes[ax_index].set_title(label)


def fast_stft(signal, x, window=lambda t: 1):
    f, t, Zxx = scipy.signal.stft(signal, fs=sr, window='hann')
    return f, t, np.abs(Zxx)



################ BEGIN TO IGNORE ################
def get_max_indexes(coefs, num_max_indexes):
    # Obtenir à la fois les valeurs et leurs positions
    k = num_max_indexes
    flat_arr = coefs.flatten()

    # Indices des k plus grandes valeurs
    indices = np.argpartition(flat_arr, -k)[-k:]
    # print(np.argsort(flat_arr))
    # rows, cols = np.unravel_index(np.argsort(flat_arr), coefs.shape)

    # return rows, cols
    
    # Valeurs correspondantes
    values = flat_arr[indices]

    # Trier par valeur décroissante
    sorted_order = np.argsort(values)[::-1]
    values_sorted = values[sorted_order]
    indices_sorted = indices[sorted_order]

    # Convertir les indices plats en indices 2D
    rows, cols = np.unravel_index(indices_sorted, coefs.shape)

    # print("meilleures 40 valeurs avec leurs positions:")
    # for i in range(k):
    #     print(f"{i+1}: valeur={values_sorted[i]:.4f} à position ({rows[i]}, {cols[i]})")
    return rows, cols


## GET BEST COEFFICIENTS
# num_max_indexes = 10000
# rows, cols = get_max_indexes(np.abs(result), num_max_indexes)
# rows, cols = rows[:num_max_indexes], cols[:num_max_indexes]

# result_ = np.zeros(result.shape)
# for i in range(num_max_indexes):
#     result_[rows[i],cols[i]] = result[rows[i],cols[i]]


# d_dual_window = discretize_window(window) # temp
# d_dual_window = np.zeros(L) # temp


## END - GET BEST COEFFICIENTS
################ END TO IGNORE ##################




if __name__ == "__main__":
    fig, axes = plt.subplots(6, 1, figsize=(14, 10)) ## changer 1er argument accordement
    # fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [1,4,1]}) ## changer 1er argument accordement


    y_lim = 2.5
    plot_signal(signal, axes[0], custom_y_lim=y_lim)
    # result = plot_fstdft(signal, ax_index=1, window=window, plot_ref=True, tolerance=0.02) ## pour indicatrice
    # result = plot_fstdft(signal, ax_index=1, window=window, plot_ref=False, tolerance=0, linear=True)
    result = plot_fstdft(signal, axes[1], d_window=d_window, plot_ref=False)


    # plot_scipy_fstdft(signal, ax_index=2, window=window) ## je n'arrive pas à le faire fonctionner correctement..
    # plot_dft(signal, ax_index=2, module_only=True)
    # plot_fft(signal, ax_index=2, module_only=True)

    
    
    plot_window(d_window=d_window, ax=axes[4], label="Fenêtre")



    # d_dual_window = compute_dual_window(window, alpha=alpha, beta=beta)
    # d_dual_window = compute_alternate_dual_window(d_window)
    
    
    
    # xi = build_xi()
    # d_dual_window = 0.01*xi[(5,1+beta)] + 0.01*xi[(4,1+beta)] + 0.01*xi[(0,1+beta)] + compute_dual_window(window, alpha=alpha, beta=beta)
    
    
    
    canonical_dual_window = compute_dual_window(d_window, alpha=alpha, beta=beta)
    # exp_part = discretize_window(window=lambda t: (1 - np.exp(- (t/0.05)**2)))
    # d_test_window = -canonical_dual_window * exp_part
    # d_test_window = discretize_window(window=lambda t: 0.001*np.sin(2 * np.pi * t * 5))
    # d_dual_window = compute_dual_window(window, alpha=alpha, beta=beta) + approximate_window_from_dual_dir(d_test_window)
    
    # d_dual_window = d_window
    
    # from methode_iterative import approximate_compact_support_iter
    # d_dual_window = canonical_dual_window + approximate_compact_support_iter(0.1, 100)
    
    # d_dual_window = approximate_window_from_dual_dir(signal) + canonical_dual_window
    
    d_dual_window = canonical_dual_window
    
    # test = np.zeros(L, np.complex128)
    # k = 10
    # n = 2
    
    # J = np.arange(alpha)
    # NU = np.arange(alpha_t)
    # zak = np.zeros((alpha, alpha_t), dtype=np.complex128)
    # for j in J:
    #     for nu in NU:
    #         zak[j, nu] = zak_transform(d_window, j, nu)
    
    # n += alpha_t//q
    # l_0 = (n//beta)
    # nu_0: int = n - l_0 * beta
    # for j in np.arange(L):
    #     if j%alpha != k:
    #         continue
    #     l = j//alpha
    #     test[j] = - (1/alpha_t) * (np.conjugate(zak[j%alpha,n]) / np.conjugate(zak[j%alpha,nu_0])) * np.exp(2j * np.pi *l * (nu_0) / alpha_t) + (1/alpha_t) * np.exp(2j * np.pi *l * n / alpha_t)
    
    # d_dual_window = test + compute_dual_window(window, alpha=alpha, beta=beta)
    
    
    # d_dual_window /= 10
    reconstructed_signal = reconstruct_signal(result, d_window, d_dual_window, alpha, beta)
    
    # from reseau_densite import create_lattice, reconstruct_signal_from_lattice
    # lattice = create_lattice(gap=(2*alpha, 2*beta), offset=(0,0))
    # lattice += create_lattice(gap=(2*alpha, 2*beta), offset=(0,beta))
    
    # reconstructed_signal = reconstruct_signal_from_lattice(result, d_window, d_dual_window, lattice=lattice)
    # reconstructed_signal *= 1.5
    plot_signal(reconstructed_signal, axes[2], custom_y_lim=y_lim, label="Signal reconstruit")





    ## pour la visualisation
    # dual_window_vis = d_dual_window.copy()
    # dual_window_vis[:L//2] = d_dual_window[L//2:]
    # dual_window_vis[L//2:] = d_dual_window[:L//2]
    plot_window(d_dual_window, ax=axes[5], label="Fenêtre duale")


    ## plot grille alphaZ \times betaZ
    x = np.arange(0, L, alpha)/L
    y = np.arange(0, L, beta)
    X, Y = np.meshgrid(x, y)
    X_flat = X.flatten()
    Y_flat = Y.flatten()
    axes[1].scatter(X_flat, Y_flat, marker='+', color='orange', alpha=0.8)



    plot_fstdft(reconstructed_signal, axes[3], d_window=d_window, plot_ref=False, label="STFT du signal reconstruit")
    # plot_fstdft(reconstructed_signal, ax_index=3, window=window, plot_ref=False, label="STFT du signal reconstruit", tolerance=0.08)




    ## finish the plot and save
    plt.get_current_fig_manager().window.state('zoomed')
    plt.tight_layout()

    # plt.savefig('plot.pdf', bbox_inches='tight')  # inutilisé
    plt.savefig('signal_temporel.jpg', dpi=300)
    plt.show()
    
    
    # plt.close()
    fig, axes = plt.subplots(2, 1, figsize=(7, 5)) ## changer 1er argument accordement
    plot_signal(np.abs(signal - reconstructed_signal), axes[0], label="Erreur", color='red', logscale=True)
    plt.show()







