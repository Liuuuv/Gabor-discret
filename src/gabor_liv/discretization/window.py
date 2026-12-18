import numpy as np





def discretize_window(window: callable, length: int) -> np.ndarray[np.complex128]: ## takes a function and discretizes it into a L-array
    """Takes a function defined on [-1/2, 1/2] and returns its discretized version (on [0, L//2[ U [-L//2, 0[)

    Args:
        window (callable): _description_
        length (int): _description_

    Returns:
        _type_: _description_
    """
    # # if normalize:
    # #     return window(np.linspace(-0.5, 0.5, length, dtype=np.complex128))
    # #     # return window(L_sampling/L) # il faut plot [0,1]
    # # else:
    # #     return window(L_sampling/length)
    # if length == L:
    #     return window(L_sampling/L)
    # else:
    #     custom_L_sampling = np.arange(0, length, dtype=np.complex128)
    #     custom_L_sampling[length//2:] = np.arange(-length//2, 0, dtype=np.complex128)
    #     return window(custom_L_sampling/length)

    
    
    ## L_sampling = [0, L//2[ U [-L//2, 0[ | to encode C^L vectors
    L_sampling = np.arange(0, length, dtype=np.complex128)
    L_sampling[length//2:] = np.arange(-length//2, 0, dtype=np.complex128)
    
    return window(L_sampling/length)
    
    