import librosa
import numpy as np


def signal_from_file(
        file_path:str,
        sr:int,
        start_at: float = 0.0,
        end_at: float = -1.0
    ) -> tuple[np.ndarray, float]:
    """Loads a signal from a filepath

    Args:
        file_path (str): _description_
        sr (int): Sampling rate
        start_at (float, optional): _description_. Defaults to 0.0.
        end_at (float, optional): _description_. Defaults to -1.0.

    Returns:
        tuple[np.ndarray, float]: returns the signal and the duration of it.
    """
    
    signal, _ = librosa.load(file_path, sr=sr)
    
    if end_at > 0.0:
        signal = signal[int(sr * start_at):int(sr * end_at)]
    else:
        signal = signal[int(sr * start_at):]
    
    
    return signal, len(signal) / sr