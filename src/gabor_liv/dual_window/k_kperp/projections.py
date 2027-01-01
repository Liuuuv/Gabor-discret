from ...transforms.zak_transform import zak_transform
from ...exterior_tools.linear_algebra import scalar_product
from ...verifications import compute_pq

import numpy as np
import matplotlib.pyplot as plt


def approximate_window_from_k(d_test_window, alpha, beta, basis_k: dict, ax_to_plot=None, ax_phase=None, fig=None, return_coefs=False):
    ## basis_k is chi
    
    # if basis is None:
    #     zak_g = zak_transform_fast(d_window)
        
        
    #     if q == 2:
    #         xi_ = xi.copy()
    #         for k,l in xi.keys():
    #             xi_[(k,l)] /= scalar_product(xi[(k,l)], xi[(k,l)]) ** 0.5
    #         basis = xi_
    #     else:
    #         basis = build_orthonormal_xi(zak_g, xi)
    
    L: int = len(d_test_window)
    alpha_t: int = L // alpha
    
    p,q = compute_pq(alpha, beta, L)
    assert (p,q) == (1,2)
    
    K = np.arange(alpha)
    L_ = np.arange(beta)
    result_raw = np.zeros((alpha, beta), dtype=np.complex128)
    
    for k in K:
        for l in L_:
            result_raw[k, l] = scalar_product(basis_k[(k,l)], d_test_window)
            # result_raw[k, l] = scalar_product(xi[(k,l + beta)], d_test_window)
    
    if ax_to_plot:
        result = result_raw.copy()
        result = np.abs(result)
        # result = np.log(result)
        result = np.transpose(result)
        mesh = ax_to_plot.pcolormesh(K, L_, result)
        # m = axes[2].heatmap(result, cmap='dusk')
        ax_to_plot.set_title("Module des coefficients dans $\mathcal{K}$")
        # cbar = fig.colorbar(mesh, ax=ax_to_plot, label='Valeur')
        cbar = fig.colorbar(mesh, ax=ax_to_plot)
    
    if ax_phase is not None:
        result = result_raw.copy()
        mask = (np.abs(result) < 10e-5) ## contrer les présupposées erreurs numériques
        result[mask] = np.nan
        phase = np.angle(result)
        phase = np.transpose(phase)
        mesh_phase = ax_phase.pcolormesh(K, L_, phase, shading='auto', cmap='hsv', vmin=-np.pi, vmax=np.pi)
        # plt.colorbar(mesh_phase, ax=ax_phase, label='Phase [rad]')
        plt.colorbar(mesh_phase, ax=ax_phase)
        ax_phase.set_title("Phase des coefficients dans $\mathcal{K}$")
    
    reconstructed = np.zeros(L, dtype=np.complex128)
    for k in K:
        for l in L_:
            reconstructed += result_raw[k, l] * basis_k[(k,l)]
            # reconstructed += result_raw[k, l] * xi[(k,l + beta)]
    
    if return_coefs:
        return reconstructed, result_raw
    else:
        return reconstructed


def approximate_window_from_dual_dir(d_test_window, alpha, beta, basis_k_perp: dict, ax_to_plot: plt.Axes=None, ax_phase=None, fig=None, return_coefs: bool = False):
    ## projection onto K^\perp
    ## basis_k_perp is xi
    ## p,q = 1,2
    
    # if basis is None:
    #     zak_g = zak_transform_fast(d_window)
    #     xi = build_xi(zak_g=zak_g)
        
    #     if q == 2:
    #         xi_ = xi.copy()
    #         for k,l in xi.keys():
    #             xi_[(k,l)] /= scalar_product(xi[(k,l)], xi[(k,l)]) ** 0.5
    #         basis = xi_
    #     else:
    #         basis = build_orthonormal_xi(zak_g, xi)
    
    L: int = len(d_test_window)
    alpha_t: int = L // alpha
    
    p,q = compute_pq(alpha, beta, L)
    assert (p,q) == (1,2)
    
    K = np.arange(alpha)
    L_ = np.arange(alpha_t - beta)
    result_raw = np.zeros((alpha, alpha_t - beta), dtype=np.complex128)
    
    for k in K:
        for l in L_:
            result_raw[k, l] = scalar_product(basis_k_perp[(k,l + beta)], d_test_window)
            # result_raw[k, l] = scalar_product(xi[(k,l + beta)], d_test_window)
    
    if ax_to_plot:
        result = result_raw.copy()
        result = np.abs(result)
        # result = np.log(result)
        result = np.transpose(result)
        
        ## colormesh version
        # mesh = ax_to_plot.pcolormesh(K, L_, result)
        # ax_to_plot.set_title("Module des coefficients dans $\mathcal{K}^\perp$")
        # cbar = fig.colorbar(mesh, ax=ax_to_plot)
        
        ## imshow version
        im = ax_to_plot.imshow(
            result,
            cmap='viridis',
            origin='lower',
            aspect='auto',
            extent=[K.min(), K.max(), L_.min(), L_.max()],
            interpolation='none'
        )

        ax_to_plot.set_title(r"Module des coefficients dans $\mathcal{K}^\perp$")
        cbar = fig.colorbar(im, ax=ax_to_plot)
    
    if ax_phase is not None:
        result = result_raw.copy()
        mask = (np.abs(result)) < 1e-12 * np.max(np.abs(result)) ## contrer les présupposées erreurs numériques
        result[mask] = np.nan
        phase = np.angle(result)
        phase = np.transpose(phase)
        mesh_phase = ax_phase.pcolormesh(K, L_, phase, shading='auto', cmap='hsv', vmin=-np.pi, vmax=np.pi)
        # plt.colorbar(mesh_phase, ax=ax_phase, label='Phase [rad]')
        plt.colorbar(mesh_phase, ax=ax_phase)
        ax_phase.set_title("Phase des coefficients dans $\mathcal{K}^\perp$")
    
    reconstructed = np.zeros(L, dtype=np.complex128)
    for k in K:
        for l in L_:
            reconstructed += result_raw[k, l] * basis_k_perp[(k,l + beta)]
            # reconstructed += result_raw[k, l] * xi[(k,l + beta)]
    
    if return_coefs:
        return reconstructed, result_raw
    else:
        return reconstructed