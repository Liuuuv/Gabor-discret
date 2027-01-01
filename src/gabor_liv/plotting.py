import numpy as np
import matplotlib.pyplot as plt
import time as time

# import matplotlib as mpl
# mpl.rcParams['path.simplify'] = True
# mpl.rcParams['path.simplify_threshold'] = 1.0


# def plot_window(d_window, ax, is_discrete=True, label="", custom_y_lim=0.0, color=None):
#     # if is_discrete:
#     #     window = window_.copy()
#     #     window[:L//2] = window_[L//2:]
#     #     window[L//2:] = window_[:L//2]
#     # else:
#     #     window = window_
#     window = d_window.copy()
#     window[:L//2] = d_window[L//2:]
#     window[L//2:] = d_window[:L//2]
    
#     if color:
#         ax.plot(np.linspace(-duration/2,duration/2,L), np.real(window), color=color, alpha=0.7, linewidth=1.0)
#     else:
#         ax.plot(np.linspace(-duration/2,duration/2,L), np.real(window), color='blue', alpha=0.7, linewidth=1.0)
#     ax.plot(np.linspace(-duration/2,duration/2,L), np.imag(window), color='red', alpha=0.7, linewidth=1.0)
#     # ax.set_xlabel("Progression")
#     # ax.set_ylabel("Amplitude")
#     ax.grid(True, alpha=0.3)
    
#     ax.margins(0, x=None, y=None, tight=True)
    
#     # axes[ax_index].plot(np.linspace(-0.5,0.5,L), discretize_window(window, True))
#     ax.set_title(label)
#     if custom_y_lim:
#         ax.set_ylim(-custom_y_lim, custom_y_lim)

# if __name__ == "__main__":
    
#     fig, axes = plt.subplots(2, 1, figsize=(14, 10)) ## changer 1er argument accordement
    
#     plot_window((d_window), ax=axes[0])
#     # plot_window(discretize_window(gaussian(0.1)), ax=axes[0])
#     # plot_window(discretize_window(blackman_window(0.1)), ax=axes[1])
    
    
    
#     plt.show()

def create_subplots(shape: tuple, figsize:tuple=(14, 10)) -> tuple[plt.Figure, np.ndarray[plt.Axes]]:
    """(rows, columns)

    Args:
        shape (tuple): _description_
        figsize (tuple, optional): _description_. Defaults to (14, 10).

    Returns:
        tuple: _description_
    """
    fig, axes = plt.subplots(*shape, figsize=figsize)
    if type(axes) != np.ndarray: ## 1 ax
        axes = np.array([axes])
    fig.subplots_adjust(
        top=0.94,      # Espace au-dessus du premier graphique (1.0 = bord haut)
        bottom=0.06,   # Espace en-dessous du dernier graphique (0.0 = bord bas)
        hspace=0.16,     # Espace entre les graphiques
        right=0.95,
        left=0.05,
    )
    return fig, axes

def plot_signal(
        signal:np.ndarray,
        ax:plt.Axes,
        custom_y_lim:float=0.0,
        min_time:float=0.0,
        max_time:float=1.0,
        title="",
        color='blue',
        logscale=False
    ):
    
    temps = np.linspace(min_time, max_time, len(signal))
    L = len(signal)
    duration = max_time - min_time
    sr = L / duration
    
    ax.plot(temps, signal, color=color, alpha=0.7, linewidth=0.8)
    if title == "":
        ax.set_title(f"Signal, Fréquence d'échantillonnage: {sr}")
    else:
        ax.set_title(title)
    ax.set_xlabel("Progression")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.margins(0, x=None, y=None, tight=True)
    if logscale:
        ax.set_yscale('log')
    if custom_y_lim:
        ax.set_ylim(-custom_y_lim, custom_y_lim)

def plot_window(
        d_window:np.ndarray,
        ax:plt.Axes,
        title:str="",
        custom_y_lim=0.0,
        color=None,
        scatter: bool = False,
        label = "",
        linestyle: str = '-',
        zorder:int = 0
    ):
    """Plots the discretized window

    Args:
        d_window (np.ndarray): The discretized window
        ax (plt.Axes): The ax
        title (str, optional): Title of the plot. Defaults to "".
        custom_y_lim (float, optional): _description_. Defaults to 0.0.
        color (_type_, optional): for the real part. Defaults to None.
    """
   
    L = len(d_window)
    duration = 1.0
    
    window = d_window.copy()
    window[:L//2] = d_window[L//2:]
    window[L//2:] = d_window[:L//2]
    
    
    args = [
        np.linspace(-duration/2, duration/2, L),
        np.real(window)
    ]
    kwargs = {
        "color": "blue",
        "alpha": 0.8,
        "linewidth": 1.0,
        "zorder": zorder
    }
    
    kwargs["linestyle"] = linestyle
    
    if color is not None:
        kwargs["color"] = color
    else:
        imag = np.imag(window)
        if len(np.nonzero(imag)) != 0:
            ax.plot(np.linspace(-duration/2,duration/2,L), np.imag(window), **{**kwargs, "color": 'red', "linestyle": 'dashed'})
    
    
    if scatter:
        ax.scatter(*args, **kwargs, marker='+')
    else:
        if label:
            kwargs["label"] = label
        ax.plot(*args, **kwargs)
    
    # ax.set_xlabel("Progression")
    ax.grid(True, alpha=0.3)
    
    ax.margins(0, x=None, y=None, tight=True)
    
    # axes[ax_index].plot(np.linspace(-0.5,0.5,L), discretize_window(window, True))
    if title:
        ax.set_title(title)
    if custom_y_lim:
        ax.set_ylim(-custom_y_lim, custom_y_lim)
    if label:
        # if ax.get_legend() == None:
        ax.legend()



def plot_stft(
        stft_raw:np.ndarray,
        ax:plt.Axes,
        sr:int,
        time_step:int=1,
        freq_step:int=1,
        title="",
        tolerance=-1,
        linear=False,
        show_full=False,
        log_scale:bool=False,
        max_freq:int=None, ## overrides show_full
        max_point:int=500_000
    ):
    
    print("plot_fstdft called...")
    
    L = len(stft_raw[0])
    print("Calulated sampling rate:", sr)
    
    ## anti pc-killer :)
    # max_freq_plotted = sr // (2.0 if not show_full else 1.0) if max_freq is None or max_freq > sr / 2.0 else max_freq
    max_freq_plotted = min(
        int(sr // 2) if not show_full else len(stft_raw),
        int(np.ceil(max_freq * L / sr)) if max_freq is not None else np.inf
    )
    print('max_freq_plotted', max_freq_plotted)
    def compute_how_many_points_to_plot() -> float:
        
        num_freq = max_freq_plotted / (freq_step)
        
        num_time = len(stft_raw[0]) / time_step
        
        return num_freq * num_time
        
    num_points_to_plot = compute_how_many_points_to_plot()
    while (num_points_to_plot > max_point):
        time_step *= 2
        # freq_step *= 2
        num_points_to_plot = compute_how_many_points_to_plot()
        print('TOO MANY POINTS TO PLOT, new time_step, freq_step:', time_step, freq_step)
    
    start_time: float = time.time()
    
    # assert ax != None, "Please provide an ax"
    
    
    
    # assert L % time_step == 0, f"Time step ({time_step}) does not divide the signal length ({L})"
    # assert (L // 2) % freq_step == 0, f"Time step ({freq_step}) does not divide the Nyquist frequency ({L // 2})"
        
    
    if not show_full:
        stft_raw = stft_raw[:int(sr / 2),:]
    else:
        stft_raw = stft_raw[:,:]
    
    sampled_stft_raw = stft_raw[::freq_step, ::time_step]
    
    if linear:
        result = np.abs(sampled_stft_raw)
    else:
        result = np.abs(sampled_stft_raw) ** 2
    
    # result /= np.max(result) if np.max(result) != 0.0 else 1.0
    
    if tolerance >= 0:
        result[result < tolerance] = 0
    # else:
    #     result[result < 0.005] = 0
    nonzero_y, nonzero_x = np.nonzero(result)
    
    if len(nonzero_y) == 0:
        return 0  # Tout est nul, seuil à 0
    
    last_nonzero_y = np.max(nonzero_y)
    # result = result[:last_nonzero_y + 1,:]
    
    
    if ax:
        print("Plotting FSTDFT...")
        print("Shape: ", result.shape)
        freq = np.linspace(0, max_freq_plotted, sampled_stft_raw.shape[0]) if not show_full else np.linspace(0, L, sampled_stft_raw.shape[0])
        # temps = np.linspace(min_time, max_time, int(duration * sr) // time_step)
        temps = np.linspace(0, L / sr, sampled_stft_raw.shape[1], endpoint=False)
        # ax.pcolormesh(temps, freq, result, shading='gouraud')
        
        
        
        # ax.pcolormesh(temps, freq, result)
        ax.imshow(
            result,
            extent=[temps[0], temps[-1], freq[0], freq[-1] * sr / L],
            origin='lower',
            aspect='auto',
            interpolation='nearest'
        )
        
        if log_scale:
            ax.set_yscale("log")
        
        
        if title != "":
            ax.set_title(title)
        else:
            ax.set_title("Short-time Fourier Transform")
        
        ax.set_ylabel('Frequency')
        ax.set_xlabel('Progress')
        # ax.set_xlim(0.0, L / sr)
        # if max_freq != None:
        # ax.set_ylim(0, max_freq_plotted + 1)
        # else:
        #     ax.set_ylim(0, last_nonzero_y + 1)
        
        # if plot_ref:
        #     plot_time_frequencies_reference(ax=ax)
            
    print(f"End call of plot_fstdft, time {time.time() - start_time}s")


#### FOR REF, DELETE THIS SOMEDAY
# def plot_stft2(
#     stft_raw,
#     ax,
#     sr,
#     time_step=1,
#     freq_step=1,
#     title="",
#     max_freq=None,
#     linear=False
# ):
#     L = stft_raw.shape[0]

#     # Sélection des fréquences positives
#     if max_freq is None:
#         max_freq = sr / 2

#     index_max_freq_plotted = min(
#         sr // 2,
#         int(np.ceil(max_freq * L / sr))
#     )

#     stft_raw = stft_raw[:index_max_freq_plotted, :]

#     # Sous-échantillonnage
#     sampled = stft_raw[::freq_step, ::time_step]

#     # Fréquences exactes
#     freq = np.arange(index_max_freq_plotted)[::freq_step] * sr / L

#     # Temps exacts
#     temps = np.arange(stft_raw.shape[1])[::time_step] / sr

#     result = np.abs(sampled) if linear else np.abs(sampled)**2

#     ax.imshow(
#         result,
#         extent=[
#             temps[0],
#             temps[-1] + time_step / sr,
#             freq[0],
#             freq[-1] + freq_step * sr / L
#         ],
#         origin="lower",
#         aspect="auto",
#         interpolation="nearest"
#     )

#     ax.set_ylim(0, max_freq)
#     ax.set_xlabel("Temps (s)")
#     ax.set_ylabel("Fréquence (Hz)")
#     ax.set_title(title)




from matplotlib.ticker import MaxNLocator
def plot_nsstft(
        nsstft_raw: np.ndarray,
        ax: plt.Axes,
        center_frequencies: np.ndarray,
        alphas: np.ndarray = None,
        min_time: float = 0.0,
        max_time: float = 1.0,
        freq_step: int = 1,
        time_step: int = 1,
        title: str = "Non-stationary Gabor transform",
        linear: bool = False,
        full_plot: bool = False,
        max_points: int = 250_000,
        same_height: bool = False
    ):
    print("Plotting NSSTFT...")
    
    if not full_plot:
        nsstft_raw  = nsstft_raw[:,:nsstft_raw.shape[1] // 2]
        center_frequencies = center_frequencies[:len(center_frequencies) // 2]

    
    ## anti pc-killer :)
    while (len(nsstft_raw) * len(nsstft_raw[0]) / (time_step * freq_step) > max_points):
        time_step *= 2
        # freq_step *= 2
        print('TOO MANY POINTS TO PLOT, new time_step, freq_step:', time_step, freq_step)
    
    start_time = time.time()

    
    ## nsstft_raw MUST BE FULL (ALPHA_n = 1)
    print('nsstft_raw shape', nsstft_raw.shape)
    L = len(nsstft_raw)
    beta_t = len(nsstft_raw[0])
    duration = max_time - min_time
    sr = duration * L
    
    if alphas is None:
        alphas = np.ones(L, dtype=int)
    else:
        alphas = np.asarray(alphas, dtype=int)
    
    
    sampled_nsstft_raw = nsstft_raw[::time_step, ::freq_step]
    
    if linear:
        result = np.abs(sampled_nsstft_raw)
    else:
        result = np.abs(sampled_nsstft_raw) ** 2

    result /= np.max(result)
    
    if ax:
        print("Plotting FSTDFT...")
        print("Shape: ", result.shape)
        # freq = np.linspace(0, L//2, (L//2) // freq_step) if not show_full else np.linspace(0, L, L // freq_step)
        
        # freq = np.arange(1, sampled_nsstft_raw.shape[1] + 1)
        
        temps = np.linspace(min_time, max_time, sampled_nsstft_raw.shape[0], endpoint=False)
        # ax.pcolormesh(temps, freq, result, shading='gouraud')
        
        print("temps ", temps.shape)
        
        print("result ", result.shape)
        
        if not same_height:
            freq = center_frequencies[::freq_step]
            print("freq ", freq.shape)
            ax.pcolormesh(
                temps,
                freq,
                np.transpose(result)
            )
            ax.set_yticks(center_frequencies)
        else:
            freq = np.arange(len(center_frequencies[::freq_step]))
            print("freq ", freq.shape)
            ax.pcolormesh(
                temps,
                freq,
                np.transpose(result),
                shading="nearest"
            )
            ax.set_yticks(freq)
            ax.set_yticklabels(np.round(center_frequencies[::freq_step], 1))
        
        # ax.set_yticklabels(
        #     [f"{center_frequencies[i]}" for i in tick_indices]
        # )
        
        
        
        
        
        
        
        
        
        
        
        # if log_scale:
        #     ax.set_yscale("log")
        
        
        if title != "":
            ax.set_title(title)
        else:
            ax.set_title("Short-time Fourier Transform")
        
        ax.set_ylabel('Frequency')
        ax.set_xlabel('Progress')
        # ax.set_xlim(min_time, max_time)
        # if max_freq != None:
        #     ax.set_ylim(0, max_freq + 1)
        # else:
        #     ax.set_ylim(0, last_nonzero_y + 1)
        
        # if plot_ref:
        #     plot_time_frequencies_reference(ax=ax)

    print(f"End plotting NSSTFT, time {time.time() - start_time}s")



# def plot_stft_arg(
#         stft_raw:np.ndarray,
#         ax:plt.Axes,
#         min_time:float=0.0,
#         max_time:float=1.0,
#         time_step:int=1,
#         freq_step:int=1,
#         title="",
#         tolerance=-1,
#         show_full=False,
#         log_scale:bool=False
#     ):
    
#     print("plot_fstdft called...")
#     start_time: float = time.time()
    
#     # assert ax != None, "Please provide an ax"
    
#     L = len(stft_raw)
#     duration = max_time - min_time
#     sr = duration * L
    
#     assert L % time_step == 0, f"Time step ({time_step}) does not divide the signal length ({L})"
#     assert (L // 2) % freq_step == 0, f"Time step ({freq_step}) does not divide the Nyquist frequency ({L // 2})"
        
    
#     if not show_full:
#         result = stft_raw[:L//2,:]
#     else:
#         result = stft_raw[:,:]
    
#     phase = np.angle(result)
    
    
#     if ax:
#         print("Plotting FSTDFT ARG...")
#         print("Shape: ", phase.shape)

#         freq = np.linspace(
#             0, L // 2, (L // 2) // freq_step
#         ) if not show_full else np.linspace(
#             0, L, L // freq_step
#         )

#         temps = np.linspace(
#             min_time, max_time, int(duration * sr) // time_step
#         )

        

#         # threshold = 1e-3 * np.max(magnitude)

#         magnitude = np.abs(result)
#         phase = np.angle(result)
        
#         phase = phase[::freq_step, ::time_step]
#         magnitude = magnitude[::freq_step, ::time_step]
        
#         if tolerance > 0:
#             phase[magnitude < tolerance] = np.nan

#         # Normalisation de la phase entre 0 et 1
#         norm_phase = (phase + np.pi) / (2 * np.pi)

#         mesh = ax.pcolormesh(
#             temps,
#             freq,
#             norm_phase,
#             cmap=plt.cm.hsv,
#             vmin=0,
#             vmax=1,
#             shading="auto"
#         )

#         if log_scale:
#             ax.set_yscale("log")

#         ax.set_title(title if title else "Short-time Fourier Transform")
#         ax.set_ylabel("Frequency")
#         ax.set_xlabel("Progress")
#         ax.set_xlim(min_time, max_time)

#         # cbar = plt.colorbar(mesh, ax=ax)
#         # cbar.set_label("Phase [rad]")
#         # cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
#         # cbar.set_ticklabels([
#         #     r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"
#         # ])
            
#     print(f"End call of plot_fstdft, time {time.time() - start_time}s")



def plot_stft_arg(
        stft_raw: np.ndarray,
        ax: plt.Axes,
        min_time: float = 0.0,
        max_time: float = 1.0,
        time_step: int = 1,
        freq_step: int = 1,
        title="",
        tolerance=-1,
        show_full=False,
        log_scale: bool=False,
        cax: plt.Axes=None,
        alpha_min: float=0.05,
        gamma: float=1.0
    ):

    print("plot_stft_arg called...")
    start_time = time.time()

    L = stft_raw.shape[0]
    n_times = stft_raw.shape[1]

    assert time_step > 0
    assert freq_step > 0
    assert L % 2 == 0
    assert 0 <= alpha_min <= 1
    assert gamma > 0

    # Sélection des fréquences
    if not show_full:
        result = stft_raw[:L//2, :]
        freq = np.arange(L//2)
    else:
        result = stft_raw
        freq = np.arange(L)

    # Phase et amplitude
    phase = np.angle(result)
    magnitude = np.abs(result) ** 2

    # Normalisation de l'amplitude entre 0 et 1
    max_magnitude = np.max(magnitude)

    if max_magnitude > 0:
        norm_magnitude = magnitude / max_magnitude
    else:
        norm_magnitude = np.zeros_like(magnitude)

    # Sous-échantillonnage
    phase = phase[::freq_step, ::time_step]
    norm_magnitude = norm_magnitude[::freq_step, ::time_step]
    freq = freq[::freq_step]

    # Axe temporel
    temps = np.linspace(
        min_time, max_time, n_times, endpoint=False
    )[::time_step]

    # Vérification des dimensions
    assert phase.shape == (len(freq), len(temps))

    # Gestion de l'échelle logarithmique
    if log_scale:
        valid = freq > 0
        freq = freq[valid]
        phase = phase[valid, :]
        norm_magnitude = norm_magnitude[valid, :]

    # Couleur donnée par la phase
    norm_phase = (phase + np.pi) / (2 * np.pi)
    rgb = plt.cm.hsv(norm_phase)[..., :3]

    # Transparence donnée par l'amplitude
    alpha = alpha_min + (1 - alpha_min) * norm_magnitude**gamma

    # Masquage optionnel des faibles amplitudes
    if tolerance > 0:
        alpha[norm_magnitude < tolerance / max_magnitude] = 0

    # Construction de l'image RGBA
    rgba = np.concatenate(
        [rgb, alpha[..., np.newaxis]],
        axis=-1
    )

    # Tracé
    mesh = ax.pcolormesh(
        temps,
        freq,
        np.zeros_like(phase),
        shading="auto"
    )

    mesh.set_array(None)
    mesh.set_facecolors(rgba.reshape(-1, 4))

    if log_scale:
        ax.set_yscale("log")

    ax.set_title(title if title else "STFT - Phase / Amplitude")
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Progress")
    ax.set_xlim(min_time, max_time)

    # Colorbar de phase
    if cax is not None:
        mappable = plt.cm.ScalarMappable(
            cmap=plt.cm.hsv,
            norm=plt.Normalize(vmin=-np.pi, vmax=np.pi)
        )

        cbar = plt.colorbar(mappable, cax=cax)
        cbar.set_label("Phase [rad]")
        cbar.set_ticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
        cbar.set_ticklabels([
            r"$-\pi$", r"$-\pi/2$", "0",
            r"$\pi/2$", r"$\pi$"
        ])

    print(
        f"End call of plot_stft_arg, "
        f"time {time.time() - start_time}s"
    )

    return mesh


def plot_zak_transform(
        zak_coefs: np.ndarray,
        ax=None,
        title="",
        squared:bool=False
    ):
    """

    Args:
        d_window (_type_, optional): _description_. Defaults to None.
        ax (_type_, optional): _description_. Defaults to None.
        label (str, optional): _description_. Defaults to "".
        bars (bool, optional): _description_. Defaults to False.
        zak_precomputed (_type_, optional): _description_. Defaults to None.
        piecewise (bool, optional): Performs the piecewise zaktransform is p==1. Defaults to False.

    Returns:
        _type_: _description_
    """
    
    print("Plotting zak transform", title)
    alpha = len(zak_coefs)
    alpha_t = len(zak_coefs[0])
    J = np.arange(alpha)
    NU = np.arange(alpha_t)
    
    
    
    if ax:
    
        result = zak_coefs.copy()
        
        # Module pour la hauteur
        Z = np.abs(result)
        
        if squared:
            Z = Z ** 2
        
        # Phase pour la couleur
        phase = np.angle(result)
        
        J, NU = np.meshgrid(J, NU)
        Z = np.transpose(Z)
        phase = np.transpose(phase)
        
        # Normalisation de la phase pour la couleur
        norm_phase = (phase + np.pi) / (2 * np.pi)  # entre 0 et 1
        
        surf = ax.plot_surface(J, NU, Z, facecolors=plt.cm.hsv(norm_phase), alpha=0.9)
        
        import matplotlib.ticker as ticker
        ax.zaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False, useMathText=False))
        ax.ticklabel_format(axis="z", style="plain")
        
        ax.set_xlabel("j")
        ax.set_ylabel("$\\nu$")
        ax.set_zlabel("Module")
        ax.set_title(f"{title}")
        
        mappable = plt.cm.ScalarMappable(cmap=plt.cm.hsv)
        mappable.set_array(phase)
        plt.colorbar(mappable, ax=ax, label="Phase [rad]")




### refaire
def plot_complex_function_3d(f, title="Complex function"):
    L = len(f)
    x = np.arange(L)
    f = np.asarray(f)


    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        x,
        f.real,
        f.imag,
        linewidth=1.5,
        label="f(n)"
    )

    ax.set_xlabel("n")
    ax.set_ylabel("Re(f(n))")
    ax.set_zlabel("Im(f(n))")
    ax.set_title(title)

    ax.legend()
    plt.tight_layout()
    plt.show()