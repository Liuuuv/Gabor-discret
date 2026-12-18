import numpy as np
import time
import gabor_liv as gb
import matplotlib.pyplot as plt




# def phase_fft(signal: np.ndarray):
#     phased_signal = np.zeros_like(signal)
#     for i in range(len(phased_signal)):
#         ## ONLY FOR [0,1] SIGNALS*
#         t: float = i / len(phased_signal)
#         phased_signal[i] = signal[i] * np.exp(1j * 2.0 * np.pi * t * phase(t))
    
#     return np.fft.fft(signal)


def phase_stft(signal, d_window:np.ndarray, only_grid:bool=False, alpha: int = 1, beta: int = 1, phase=None):
    print("Calcul de la FSTDFT généralisée...")
    start_time = time.time()

    L = len(signal)

    if len(d_window) != L:
        raise ValueError("La fenêtre doit avoir la même longueur que le signal.")

    if alpha < 1 or beta < 1:
        raise ValueError("alpha et beta doivent être >= 1.")

    # Positions temporelles
    if not only_grid:
        x_indices = np.arange(L)
    else:
        x_indices = np.arange(0, L, alpha)

    if len(x_indices) == 0:
        raise ValueError("x_indices est vide.")

    # Construction de la phase
    phased_array = np.zeros_like(signal, dtype=np.complex128)
    for i in range(len(phased_array)):
        ## ONLY FOR [0,1] SIGNALS*
        t: float = i / len(phased_array)
        phased_array[i] =  np.exp(2j * np.pi * t * phase(t))

    
    if phased_array.shape != (L,):
        raise ValueError("phi doit être un tableau de longueur L.")

    # Multiplication par exp(-2 pi i phi[n])
    # phase_factor = np.exp(-2j * np.pi * phased_array)
    phase_factor = np.conj(phased_array)

    # Fenêtres translatées circulairement
    indices = (
        np.arange(L)[None, :] - x_indices[:, None]
    ) % L

    window_matrix = d_window[indices]

    # Signal fenêtré
    windowed = (
        signal[None, :]
        * np.conjugate(window_matrix)
    )

    # Application de la phase non linéaire
    windowed = windowed * phase_factor[None, :]

    # Transformation de Fourier
    result = np.fft.fft(windowed, axis=1)

    # Sous-échantillonnage fréquentiel
    result = result[:, ::beta]

    # Convention de sortie : (fréquences, temps)
    result = result.T

    print(
        f"Fin FSTDFT généralisée : "
        f"{time.time() - start_time:.3f} s"
    )

    return result

# test = np.array([
#     [1, 2, 3],
#     [4, 5, 6]
# ])

# print(test.shape)


if __name__ == '__main__':
    
    def phase(t):
        # return t
        # return 40 * t
        return 40 * t ** 2 + 5 * t
    
    L = 500
    def get_signal() ->  np.ndarray:
        signal = np.zeros(L, dtype=np.complex128)
        for i in range(L):
            t = i / L
            
            
            # signal[i] += np.sin(2 * np.pi * 50 * t)
            # if t >= 0.25 and t <= 0.75:
            #     signal[i] += np.exp(2j * np.pi * t * (40 * t + 10))
            
            signal[i] += np.exp(2j * np.pi * t * (40 * t ** 2 + 5 * t + 10))
            
            
        return signal
        
    signal = get_signal()

    alpha = 25
    beta = 10
    assert gb.verify_parameters(alpha, beta, L)
    
    fig, axes = gb.plotting.create_subplots(
        shape=(2,1)
    )
    
    d_window = gb.windows.gaussian(
        sigma=0.1,
        length=L
    )
    
    coefs = phase_stft(
        signal=signal,
        d_window=d_window,
        phase=phase
    )
    stft = gb.stft(
        signal=signal,
        d_window=d_window
    )
    
    max_freq = 150
    gb.plotting.plot_stft(
        coefs,
        axes[0],
        title="Modified stft",
        max_freq=max_freq
    )
    
    gb.plotting.plot_stft(
        stft,
        axes[1],
        title="stft",
        max_freq=max_freq
        
    )
    
    fig.set_figwidth(10)
    fig.set_figheight(7)
    plt.show()