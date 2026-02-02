from joblib import Parallel, delayed
import numpy as np

def higuchi_fd(x, kmax=10):
    """
    Calculate Higuchi Fractal Dimension of a time series x.
    kmax: Maximum time lag (scale). Common values for EEG are 6 to 10.
    """
    x = np.array(x, dtype=np.float64)
    N = len(x)
    
    L_k = []
    x_k = []
    
    for k in range(1, kmax + 1):
        Lk = 0
        for m in range(k):
            # Create sub-sequence
            idxs = np.arange(m, N, k)
            sub_seq = x[idxs]
            # n_sub = len(sub_seq) # Unused
            
            # Calculate length sum
            L_m_k = np.sum(np.abs(np.diff(sub_seq)))
            
            # Normalization factor (N-1) / (floor((N-m)/k) * k)
            norm = (N - 1) / (np.floor((N - m) / k) * k)
            
            Lk += L_m_k * norm
        
        # Average length at k
        L_k.append(Lk / k)
        x_k.append(1.0 / k)

    # Linear regression in log-log scale
    # ln(L(k)) ~ D * ln(1/k)
    coeffs = np.polyfit(np.log(x_k), np.log(L_k), 1)
    
    return coeffs[0]

def petrosian_fd(x):
    """
    Calculate Petrosian Fractal Dimension.
    """
    x = np.array(x)
    N = len(x)
    
    # Calculate derivative (diff)
    diff = np.diff(x)
    
    # Count sign changes in the derivative (zero crossings of derivative)
    # This corresponds to local extrema in the original signal
    # np.signbit returns True for negative, False for non-negative
    # np.diff(signbit) will be True (or 1) where sign changes
    N_delta = np.sum(np.diff(np.signbit(diff)) != 0) 
    
    # Formula: log10(N) / (log10(N) + log10(N / (N + 0.4 * N_delta)))
    return np.log10(N) / (np.log10(N) + np.log10(N / (N + 0.4 * N_delta)))

def extract_fractals_single(signal):
    hfd = higuchi_fd(signal, kmax=10)
    pfd = petrosian_fd(signal)
    return [hfd, pfd]

def process_fractals(X_raw):
    """
    Apply Fractal extraction to the whole dataset using parallel processing.
    """
    signals = X_raw.values if hasattr(X_raw, 'values') else X_raw
    results = Parallel(n_jobs=-1)(delayed(extract_fractals_single)(signal) for signal in signals)
    return np.array(results)
