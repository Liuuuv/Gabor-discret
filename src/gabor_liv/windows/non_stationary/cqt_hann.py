import numpy as np

from ...discretization import discretize_window


def hann(t: float, width: float):
    ## width because otherwise it wraps. No way to know.
    ## supported on [-width/2, width/2]
    
    t = np.real(t)
    t = (t + 0.5) % 1.0 - 0.5
    
    # return np.exp(- np.pi * (t / 0.01) ** 2)
    return np.where(
        np.abs(t) < .5 * width,
        1.0 - 0.5 * (1 - np.cos(2.0 * np.pi * t / width)),
        0.0
    )

def construct_cqt_fourier_windows(length: int, xi_min: int, xi_max: int = np.inf, num_bins: int = 5, base: float = 2.0, return_supports_widths: bool = False) -> tuple[np.ndarray, np.ndarray]:
    ############################ search for N
    N = 0
    N_max = int(np.floor(num_bins * np.log2((length / 2) / xi_min))) + 1
    for n in range(1, N_max + 1):
        if xi_min * base ** (n / num_bins) >= xi_max:
            N = n
            break
    if N == 0: ## xi_max too large
        N = N_max
    ##############
    
    center_frequencies = []
    d_windows = []
    if return_supports_widths:
        support_widths = np.zeros(2 * N + 2)
    
    Q_factor: float = 1 / (2 ** (1/num_bins) - 2 ** (-1/num_bins))
    print("Q_factor",Q_factor)
    for i in range(2 * N + 2):
        if i == 0 or i == N + 1:
            if i == 0:
                d_windows.append(
                    discretize_window(
                        lambda t: hann(t, 2 * xi_min / length),
                        length
                    )
                )
                center_frequencies.append(0.0)
                if return_supports_widths:
                    support_widths[i] = 2 * xi_min
            else:
                d_windows.append(
                    discretize_window(
                        lambda t: hann((t - 0.5), 1.0 - 2 * center_frequencies[N] / length),
                        length
                    )
                )
                center_frequencies.append(length // 2)
                if return_supports_widths:
                    support_widths[i] = length - 2 * center_frequencies[N]
            continue
        
        
        if i <= N:
            freq_i: float = xi_min * base ** ((i - 1) / num_bins)
        else:
            freq_i: float = length - center_frequencies[2 * N + 2 - i]
        
        center_frequencies.append(freq_i)
        
        if i <= N:
            Omega_i = freq_i / Q_factor
        else:
            Omega_i = center_frequencies[2 * N + 2 - i] / Q_factor

        
        
        d_windows.append(
            discretize_window(
                lambda t: hann( ((t - freq_i / length)), Omega_i / length ),
                length
            )
        )
        if return_supports_widths:
            support_widths[i] = Omega_i
        
    
    if not return_supports_widths:
        return d_windows, np.array(center_frequencies)
    else:
        return d_windows, np.array(center_frequencies), support_widths
        

def construct_cqt_windows_hann(length: int, xi_min: int, xi_max: int = np.inf, num_bins: int = 5, base: float = 2.0, return_supports_widths: bool = False) -> tuple[np.ndarray, np.ndarray]:
    print('Constructiong windows')
    if return_supports_widths:
        d_windows, center_frequencies, support_widths = construct_cqt_fourier_windows(length, xi_min, xi_max, num_bins, base, return_supports_widths=True)
    else:
        d_windows, center_frequencies = construct_cqt_fourier_windows(length, xi_min, xi_max, num_bins, base, return_supports_widths=False)
        
    num_windows: int = len(d_windows)
    for i in range(num_windows):
        d_windows[i] = np.fft.ifft(d_windows[i])
    print('Windows are constructed!')
    
    if not return_supports_widths:
        return d_windows, center_frequencies
    else:
        return d_windows, center_frequencies, support_widths
        