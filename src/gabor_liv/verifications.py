import numpy as np



def verify_parameters(
        alpha: int,
        beta: int,
        L: int
    ) -> bool:
    
    
    beta_t = L//beta
    alpha_t = L//alpha
    ok: bool = True
    
    ######## BEGIN VERIFICATIONS ########
    print()
    print("--------- BEGIN VERIFICATIONS ---------")
    print("L:", L, "; alpha:", alpha, "; beta:", beta, "; alpha*beta:", alpha*beta)
    print("alpha_tilde", alpha_t, "; beta_tilde:", beta_t, "; alpha_tilde*beta_tilde:", alpha_t*beta_t)
    print("alpha_tilde - beta =", alpha_t - beta)
    if L % beta != 0:
        print("BETA NE DIVISE PAS L")
        ok = False
    elif L % alpha != 0:
        print("ALPHA NE DIVISE PAS L")
        ok = False
    else:
        print("OK DIVISIBILITÉ")


    if alpha * beta > L:
        print("SOUS-ECHANTILLONAGE :C")
    elif alpha * beta == L:
        print("CAS CRITIQUE :D")
    else:
        print("SUR-ECHANTILLONAGE :D")

    p, q = compute_pq(alpha, beta, L)
    print(f"alpha*beta / L = {p}/{q}")
    print("--------- END VERIFICATIONS -----------")
    print()
    ######## END VERIFICATIONS ##########
    
    return ok

def compute_pq(alpha: int, beta: int, L: int) -> tuple[int, int]:
    """compute p, q coprimes such that alpha * beta / L = p/q.
    
    Does not do any verification.

    Args:
        alpha (int): _description_
        beta (int): _description_
        L (int): _description_

    Returns:
        tuple[int, int]: _description_
    """
    gcd = np.gcd(alpha * beta, L)
    p = alpha * beta // gcd
    q = L // gcd
    return p, q

def get_support_size(d_window: np.ndarray) -> int:
    """returns the number of non zero elements.

    Args:
        d_window (np.ndarray): _description_

    Returns:
        _type_: _description_
    """
    L = len(d_window)
    
    d_window_ = np.roll(d_window, -(L // 2))
    support = np.flatnonzero(np.abs(d_window_) > 0)

    
    if len(support) == 0:
        return False

    support_size = support[-1] - support[0] + 1
    return support_size