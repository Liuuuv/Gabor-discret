import numpy as np

from ..verifications import compute_pq, get_support_size
from ..transforms.zak_transform import zak_transform, zak_inverse


def compute_min_support_dual(d_window: np.ndarray, alpha: int, beta: int) -> np.ndarray:
    ## works for the painless case, with ab/L = 1/2
    L = len(d_window)
    p,q = compute_pq(alpha, beta, L)
    assert (p, q) == (1, 2), "p/q must be 1/2"
    
    support_size: int = get_support_size(d_window)
    print("support size of the window", support_size)
    print(L//beta)
    print("Painless: ", support_size <= L/beta)
    assert support_size <= L/beta, f"We're not in the painless case, Support size: {support_size} ; L/beta = {L/beta}."
    
    alpha_t: int = L // alpha
    
    ## compute N_square
    N_square = np.zeros(L)
    for j in range(L):
        for k in range(alpha_t):
            N_square[j] += 2 * np.abs(d_window[(j - alpha * k) % L]) ** 2
    
    ## check if G(g, a, b) is a frame (recall we're in painless case)
    min_of_spectrum = np.min(np.abs(N_square))
    if min_of_spectrum < 1e-13:
        assert 1 == 0, f"NOT A FRAME (up to numerical precision), the lower frame bound is {min_of_spectrum}"
    
    ## compute c_k[j]
    ckj = np.zeros((L, alpha_t), dtype=np.complex128)
    for j in range(L):
        for k in range(alpha_t):
            ckj[j, k] = d_window[j - alpha * k]

    c = 2 * beta / L

    lambda_coef = np.zeros(L, dtype=np.complex128)
    m_list = np.zeros(L)
    for j in range(L):
        
        ## find the degree (of the trigonometric polynomial)
        ckj_support = np.flatnonzero(np.abs(ckj[j, :]) > 0)

        for k in range(len(ckj_support)):
            if ckj_support[k] >= alpha_t // 2:
                ckj_support[k] = ckj_support[k] - alpha_t
        
        if len(ckj_support) == 0:
            K_g = -1
            print('AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA')
            continue
            

        # print(ckj_support)
        
        ## case the polynomial is constant
        if len(ckj_support) == 1 and ckj_support[0] == 0:
            K_g = 0
            # lambda_coef[j] = c * (ckj[j, 0] / N_square[j]) / np.conj(ckj[j, 0])
            lambda_coef[j] = 0
            continue
            
        ## actually find the degree, and define the monomial factor that reduces the degree by 1 (it is lambda[j]z^{m})
        min_index: int = np.min(ckj_support)
        max_index: int = np.max(ckj_support)
        if max_index + min_index < 0: ## case [-K, K-1]
            K_g: int = - min_index
            m_list[j] = -1
            lambda_coef[j] = (-1) ** (K_g + 1) * (c * ckj[j, K_g - 1] / N_square[j]) / np.conj(ckj[j, -K_g])
        elif max_index + min_index > 0: ## case [-K+1, K]
            K_g: int = max_index
            m_list[j] = 1
            lambda_coef[j] = (-1) ** (K_g + 1) * (c * ckj[j, -K_g + 1] / N_square[j]) / np.conj(ckj[j, K_g])
        else:
            print("c_K and c_-K are both not 0, THAT'S IMPOSSIBLE!!!")
            print("ckj_support ", ckj_support)
            assert 0 == 1
    
    
    zak_coefs = zak_transform(
        d_window=d_window,
        alpha=alpha
    )
    new_zak = zak_coefs.copy()

    for j in range(alpha):
        for nu in range(alpha_t):
            new_zak[j, nu] = c * zak_coefs[j, nu] / N_square[j] + lambda_coef[j] * np.exp(2j * np.pi * nu * m_list[j] / alpha_t) * np.conj(zak_coefs[j, (nu + alpha_t // 2) % alpha_t])

    alternate_dual = zak_inverse(new_zak, alpha)
    return alternate_dual





def compute_min_support_q(d_window: np.ndarray, alpha: int, beta: int) -> np.ndarray:
    """Computes the associated q (the quotient that controls the conditionning of the dual frame)

    Args:
        d_window (np.ndarray): _description_
        alpha (int): _description_
        beta (int): _description_

    Returns:
        np.ndarray: _description_
    """
    #### NOT WELL WRITTEN, DUPLICATES from "compute_min_support_dual" method!!!!!
    
    ## works for the painless case, with ab/L = 1/2
    L = len(d_window)
    p,q = compute_pq(alpha, beta, L)
    assert (p, q) == (1, 2), "p/q must be 1/2"
    
    support_size: int = get_support_size(d_window)
    print("support size of the window", support_size)
    print(L//beta)
    print("Painless: ", support_size <= L/beta)
    assert support_size <= L/beta, f"We're not in the painless case, Support size: {support_size} ; L/beta = {L/beta}."
    
    alpha_t: int = L // alpha
    
    ## compute N_square
    N_square = np.zeros(L)
    for j in range(L):
        for k in range(alpha_t):
            N_square[j] += 2 * np.abs(d_window[(j - alpha * k) % L]) ** 2
    
    ## check if G(g, a, b) is a frame (recall we're in painless case)
    min_of_spectrum = np.min(np.abs(N_square))
    if min_of_spectrum < 1e-13:
        assert 1 == 0, f"NOT A FRAME (up to numerical precision), the lower frame bound is {min_of_spectrum}"
    
    ## compute c_k[j]
    ckj = np.zeros((L, alpha_t), dtype=np.complex128)
    for j in range(L):
        for k in range(alpha_t):
            ckj[j, k] = d_window[j - alpha * k]

    c = 2 * beta / L

    lambda_coef = np.zeros(L, dtype=np.complex128)
    m_list = np.zeros(L)
    q_list = np.zeros(L)
    for j in range(L):
        
        ## find the degree (of the trigonometric polynomial)
        ckj_support = np.flatnonzero(np.abs(ckj[j, :]) > 0)

        for k in range(len(ckj_support)):
            if ckj_support[k] >= alpha_t // 2:
                ckj_support[k] = ckj_support[k] - alpha_t
        
        if len(ckj_support) == 0:
            K_g = -1
            print('AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA')
            continue
            

        # print(ckj_support)
        
        ## case the polynomial is constant
        if len(ckj_support) == 1 and ckj_support[0] == 0:
            K_g = 0
            # lambda_coef[j] = c * (ckj[j, 0] / N_square[j]) / np.conj(ckj[j, 0])
            lambda_coef[j] = 0
            continue
            
        ## actually find the degree, and define the monomial factor that reduces the degree by 1 (it is lambda[j]z^{m})
        min_index: int = np.min(ckj_support)
        max_index: int = np.max(ckj_support)
        if max_index + min_index < 0: ## case [-K, K-1]
            K_g: int = - min_index
            q_list[j] = ckj[j, K_g - 1] / np.conj(ckj[j, -K_g])
        elif max_index + min_index > 0: ## case [-K+1, K]
            K_g: int = max_index
            q_list[j] = ckj[j, -K_g + 1] / np.conj(ckj[j, K_g])
        else:
            print("c_K and c_-K are both not 0, THAT'S IMPOSSIBLE!!!")
            print("ckj_support ", ckj_support)
            assert 0 == 1
    
    
    return q_list
