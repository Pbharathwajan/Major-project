import numpy as np
import pywt

def extract_dwt_features(signal, wavelet='db4', level=4):
    """
    Extracts statistical features from DWT coefficients.
    Returns a list of features: [Mean_A, Std_A, Energy_A, Mean_D1, Std_D1, Energy_D1, ...]
    """
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    features = []
    
    for coeff in coeffs:
        features.append(np.mean(coeff))
        features.append(np.std(coeff))
        features.append(np.sum(coeff**2))
        # We can add more stats like Entropy, Max, Min if needed
        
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
