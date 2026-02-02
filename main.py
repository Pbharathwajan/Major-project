import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from features.dwt import process_dwt
from features.ar import process_ar
from features.fractals import process_fractals
from models.train import get_models, train_all_models, get_voting_classifier
from models.evaluate import evaluate_model
import os

def extract_features(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        
    target = df['y'].copy()
    y = np.where(target == 1, 1, 0)
    X_raw = df.drop(columns=['y'])
    
    print("Extracting DWT features (Mean, Std, Energy, Skew, Kurtosis, Entropy)...")
    X_dwt = process_dwt(X_raw) 
    
    print("Extracting AR features...")
    X_ar = process_ar(X_raw)

    print("Extracting Fractal Dimensions (HFD, PFD)...")
    X_frac = process_fractals(X_raw)
    
    # Combined: Raw + DWT + AR + Fractals
    X_concat = np.hstack([X_raw.values, X_dwt, X_ar, X_frac])
    print(f"Combined feature shape: {X_concat.shape}")
    
    return X_concat, y

def main():
    data_path = 'data/data.csv'
    if not os.path.exists(data_path):
        print("Data file not found!")
        return
        
    X_concat, y = extract_features(data_path)
    
    # Train/Test Split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_concat, y, test_size=0.15, random_state=42, stratify=y)
    
    # Scale (StandardScaler)
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # Models
    print("Initializing models...")
    models = get_models()
    voting_clf = get_voting_classifier(models)
    
    # We focus on the Voting Classifier as it achieved > 99%
    print("Training Voting Classifier (SVM + ExtraTrees + RandomForest)...")
    voting_clf.fit(X_train_scaled, y_train)
    
    print("\n--- Final Evaluation ---")
    evaluate_model(voting_clf, X_test_scaled, y_test, "Voting Classifier (Soft)")

if __name__ == "__main__":
    main()
