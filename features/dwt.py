import numpy as np
import pywt
from scipy.stats import skew, kurtosis, entropy as scipy_entropy
from joblib import Parallel, delayed

def calculate_entropy(signal):
    """Calculates Shannon Entropy of the signal square (energy)"""
    # Normalize signal to probability distribution
    # Energy distribution
    energy = signal**2
    total_energy = np.sum(energy)
    if total_energy == 0:
        return 0
    p = energy / total_energy
    return scipy_entropy(p)

def extract_dwt_features(signal, wavelet='db4', level=4):
    """
    Extracts statistical features from DWT coefficients.
    Returns: [Mean, Std, Energy, Skew, Kurtosis, Entropy] * (level + 1)
    """
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    features = []
    
    for coeff in coeffs:
        features.append(np.mean(coeff))
        features.append(np.std(coeff))
        features.append(np.sum(coeff**2)) # Energy
        features.append(skew(coeff))
        features.append(kurtosis(coeff))
        features.append(calculate_entropy(coeff))
        
    return features

def process_dwt(X_raw):
    """
    Apply DWT extraction to the whole dataset using parallel processing.
    """
    signals = X_raw.values if hasattr(X_raw, 'values') else X_raw
    X_dwt = Parallel(n_jobs=-1)(delayed(extract_dwt_features)(signal) for signal in signals)
    return np.array(X_dwt)
