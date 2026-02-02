import joblib
import numpy as np
import pandas as pd
from features.dwt import extract_dwt_features
from features.ar import extract_ar_features
# Note: In a real inference script, we would need to load the fitted scaler and PCA as well.
# This is a template for the structure.

def load_artifacts(model_path='best_model.pkl'):
    # In practice, save/load model, scaler, pca
    # model = joblib.load(model_path)
    # return model
    pass

def predict_sample(sample_signal, model, scaler, pca):
    """
    sample_signal: 1D array of 178 points
    """
    # 1. Extract Features
    dwt_feats = extract_dwt_features(sample_signal)
    ar_feats = extract_ar_features(sample_signal)
    
    # 2. Concatenate
    # Note: features must be shaped correctly (1, n_features)
    raw_feats = sample_signal.reshape(1, -1)
    dwt_feats = np.array(dwt_feats).reshape(1, -1)
    ar_feats = np.array(ar_feats).reshape(1, -1)
    
    X_concat = np.hstack([raw_feats, dwt_feats, ar_feats])
    
    # 3. Scale and PCA
    X_scaled = scaler.transform(X_concat)
    X_pca = pca.transform(X_scaled)
    
    # 4. Predict
    prediction = model.predict(X_pca)
    probability = model.predict_proba(X_pca)
    
    return prediction[0], probability[0]
