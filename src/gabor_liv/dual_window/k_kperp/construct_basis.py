from ...transforms.zak_transform import zak_transform
from ...exterior_tools.linear_algebra import scalar_product
from ...verifications import compute_pq

import numpy as np







def build_xi(zak_g:np.ndarray, orthonormal=True):
    ## (p, q) = (1/2)
    
    xi = {}

    alpha: int = zak_g.shape[0]
    alpha_t: int = zak_g.shape[1]
    beta = alpha_t // 2
    L: int = alpha * alpha_t
    q = 2
    
    
    for k in range(alpha):
        for n in range(beta, alpha_t):

            nu0 = n % beta

            vec = np.zeros(L, dtype=np.complex128)

            for l in range(alpha_t):
                j = k + l * alpha

                term1 = np.exp(2j * np.pi * l * n / alpha_t)

                c = np.conj(zak_g[k, n]) / np.conj(zak_g[k, nu0])
                term2 = c * np.exp(2j * np.pi * l * nu0 / alpha_t)

                vec[j] = (term1 - term2) / alpha_t

            xi[(k, n)] = vec
    
    if orthonormal:
        if q == 2:
            for j_0, n_0 in xi.keys():
                xi[(j_0, n_0)] /= scalar_product(xi[(j_0, n_0)], xi[(j_0, n_0)]) ** 0.5
                basis = xi
        else:
            basis = {}

            for k in range(alpha):
                for nu0 in range(beta):

                    indices = [nu0 + m*beta for m in range(1, q)]

                    ortho = []

                    for n in indices:

                        v = xi[(k,n)].copy()

                        for u in ortho:
                            v -= np.vdot(u, v) * u

                        norm = np.linalg.norm(v)

                        if norm < 1e-12:
                            raise ValueError(f"Linear dependence detected for k={k}, nu0={nu0}, n={n}")

                        v /= norm
                        ortho.append(v)

                        basis[(k,n)] = v
    return xi

def build_chi(zak_g: np.ndarray, orthonormal=True):
    ## (p, q) = (1/2)
    alpha: int = zak_g.shape[0]
    alpha_t: int = zak_g.shape[1]
    beta = alpha_t // 2
    L: int = alpha * alpha_t
    
    q=2
    
    chi = {}
    if q == 2:
        for j_0 in range(alpha):
            for n_0 in range(0, beta):


                vec = np.zeros(L, dtype=np.complex128)

                for l in range(alpha_t):
                    j = j_0 + l * alpha

                    c = zak_g[j_0, n_0 + beta] / zak_g[j_0, n_0]

                    vec[j] = (1/alpha_t) * np.exp(2j * np.pi * l * n_0 / alpha_t) * (1+(-1)**l * c)

                chi[(j_0, n_0)] = vec
    else:
        for j_0 in range(alpha):
            for n_0 in range(0, beta):
                vec = np.zeros(L, dtype=np.complex128)

                for l in range(alpha_t):
                    j = j_0 + l * alpha

                    the_sum = 0.0
                    for mu in range(q):
                        c = zak_g[j_0, n_0 + mu * beta] / zak_g[j_0, n_0]
                        the_sum += c * np.exp(2j * np.pi * l * mu / q)
                    

                    vec[j] = (1/alpha_t) * np.exp(2j * np.pi * l * n_0 / alpha_t) * the_sum

                chi[(j_0, n_0)] = vec

    if orthonormal:
        for j_0, n_0 in chi.keys():
            chi[(j_0, n_0)] /= scalar_product(chi[(j_0, n_0)], chi[(j_0, n_0)]) ** 0.5
    
    return chi