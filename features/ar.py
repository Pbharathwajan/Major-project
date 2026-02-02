import numpy as np
from statsmodels.tsa.ar_model import AutoReg
from joblib import Parallel, delayed

def extract_ar_features(signal, lags=4):
    """
    Extracts AR coefficients.
    """
    try:
        model = AutoReg(signal, lags=lags, old_names=False)
        model_fit = model.fit()
        return model_fit.params
    except:
        return np.zeros(lags + 1) # Return zeros if fit fails (rare)

def process_ar(X_raw, lags=10):
    """
    Apply AR extraction to the whole dataset using parallel processing.
    """
    signals = X_raw.values if hasattr(X_raw, 'values') else X_raw
    # Note: Statsmodels might have issues with parallel if not careful, but usually fine.
    # We need to ensure extract_ar_features is picklable.
    X_ar = Parallel(n_jobs=-1)(delayed(extract_ar_features)(signal, lags) for signal in signals)
    return np.array(X_ar)
