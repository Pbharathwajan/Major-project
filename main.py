import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from features.dwt import process_dwt
from features.ar import process_ar
from models.train import get_models, train_all_models
from models.evaluate import evaluate_model
import os

def load_and_preprocess_data(filepath, n_components=72):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        
    # Binary Classification: 1 -> Seizure (1), Others -> Non-Seizure (0)
    target = df['y'].copy()
    y = np.where(target == 1, 1, 0)
    
    X_raw = df.drop(columns=['y'])
    
    # Feature Extraction
    print("Extracting DWT features...")
    X_dwt = process_dwt(X_raw) 
    print(f"DWT Features shape: {X_dwt.shape}")
    
    print("Extracting AR features...")
    X_ar = process_ar(X_raw)
    print(f"AR Features shape: {X_ar.shape}")
    
    # Combine features: Raw (178) + DWT + AR 
    # The guide emphasizes DWT and AR, and PCA to remove redundancy.
    X_concat = np.hstack([X_raw.values, X_dwt, X_ar])
    print(f"Combined feature shape before PCA: {X_concat.shape}")
    
    # Normalize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_concat)
    
    # PCA
    print(f"Applying PCA (n_components={n_components})...")
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Shape after PCA: {X_pca.shape}")
    print(f"Explained Variance Ratio: {sum(pca.explained_variance_ratio_):.4f}")
    
    return X_pca, y

def main():
    data_path = 'data/data.csv'
    if not os.path.exists(data_path):
        print("Data file not found!")
        return
        
    X, y = load_and_preprocess_data(data_path, n_components=72)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    models = get_models()
    trained_models = train_all_models(models, X_train, y_train)
    
    results = []
    
    print("\n--- Final Evaluation on Test Set ---")
    for name, model in trained_models.items():
        res = evaluate_model(model, X_test, y_test, name)
        results.append(res)
        
    summary_df = pd.DataFrame(results)
    print("\nSummary Metrics:")
    print(summary_df)
    
    # Best model selection based on Sensitivity (Recall for Seizure is critical) + Accuracy
    # But F1 or ROC-AUC is good too. Guide lists Sensitivity.
    best_model_idx = summary_df['ROC-AUC'].idxmax()
    print(f"\nBest Model by ROC-AUC: {summary_df.iloc[best_model_idx]['Model']}")

if __name__ == "__main__":
    main()
