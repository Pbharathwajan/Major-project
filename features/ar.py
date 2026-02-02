import numpy as np
from statsmodels.tsa.ar_model import AutoReg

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

def process_ar(X_raw, lags=10): # Using order 10 as a reasonable guess for AR features
    """
    Apply AR extraction to the whole dataset.
    """
    X_ar = []
    for i in range(len(X_raw)):
        signal = X_raw.iloc[i].values if hasattr(X_raw, 'iloc') else X_raw[i]
        coeffs = extract_ar_features(signal, lags=lags)
        # AutoReg returns intercept + lags. We might just want lags.
        # But intercept is also a feature.
        X_ar.append(coeffs)
    return np.array(X_ar)
