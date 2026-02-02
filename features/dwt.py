import numpy as np
import pywt
from scipy.stats import skew, kurtosis, entropy as scipy_entropy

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
    Apply DWT extraction to the whole dataset.
    X_raw: DataFrame or Numpy array of shape (n_samples, n_timepoints)
    """
    X_dwt = []
    for i in range(len(X_raw)):
        signal = X_raw.iloc[i].values if hasattr(X_raw, 'iloc') else X_raw[i]
        feats = extract_dwt_features(signal)
        X_dwt.append(feats)
    return np.array(X_dwt)
