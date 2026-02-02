print("Importing standard libs")
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
print("Importing process_dwt")
from features.dwt import process_dwt
print("Importing process_ar")
from features.ar import process_ar
print("Importing process_fractals")
from features.fractals import process_fractals
print("Importing models")
from models.train import get_models, train_all_models, get_voting_classifier
from models.evaluate import evaluate_model
print("Importing deep learning")
from models.deep_learning import create_cnn_model, create_lstm_model
print("Importing tensorflow")
import tensorflow as tf
import os
print("Imports done")

print("Start of Main Script")

def extract_features(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        
    target = df['y'].copy()
    y = np.where(target == 1, 1, 0)
    X_raw = df.drop(columns=['y'])
    
    # DL Models usually just need the Raw signal data (reshaped to 3D)
    # But for ML we need the extracted features.
    
    print("Extracting DWT features (Mean, Std, Energy, Skew, Kurtosis, Entropy)...")
    X_dwt = process_dwt(X_raw) 
    
    print("Extracting AR features...")
    X_ar = process_ar(X_raw)

    print("Extracting Fractal Dimensions (HFD, PFD)...")
    X_frac = process_fractals(X_raw)
    
    # Combined: Raw + DWT + AR + Fractals
    X_concat = np.hstack([X_raw.values, X_dwt, X_ar, X_frac])
    print(f"Combined feature shape: {X_concat.shape}")
    
    return X_raw.values, X_concat, y

def main():
    data_path = 'data/data.csv'
    if not os.path.exists(data_path):
        print("Data file not found!")
        return
        
    X_raw, X_concat, y = extract_features(data_path)
    
    # Train/Test Split
    # We use the same split for fairness
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.15, random_state=42, stratify=y)
    X_train_feat, X_test_feat, _, _ = train_test_split(X_concat, y, test_size=0.15, random_state=42, stratify=y)
    
    # 1. ML Pipeline (Ensemble)
    print("\n=== Classical ML Pipeline (Ensemble) ===")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_feat)
    X_test_scaled = scaler.transform(X_test_feat)
    
    models = get_models()
    voting_clf = get_voting_classifier(models)
    
    print("Training Voting Classifier...")
    voting_clf.fit(X_train_scaled, y_train)
    evaluate_model(voting_clf, X_test_scaled, y_test, "Voting Classifier (ML)")
    
    # 2. Deep Learning Pipeline
    print("\n=== Deep Learning Pipeline (CNN) ===")
    
    # Reshape for DL: (Samples, TimeSteps, Features) => (N, 178, 1)
    # We normalize RAW data separately
    scaler_dl = StandardScaler()
    X_train_raw_scaled = scaler_dl.fit_transform(X_train_raw)
    X_test_raw_scaled = scaler_dl.transform(X_test_raw)
    
    X_train_dl = X_train_raw_scaled.reshape(X_train_raw.shape[0], X_train_raw.shape[1], 1)
    X_test_dl = X_test_raw_scaled.reshape(X_test_raw.shape[0], X_test_raw.shape[1], 1)
    
    print(f"DL Input Shape: {X_train_dl.shape}")
    
    cnn_model = create_cnn_model((178, 1))
    
    # Early Stopping to prevent overfitting
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    print("Training CNN...")
    history = cnn_model.fit(
        X_train_dl, y_train,
        epochs=5,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Evaluate DL
    y_pred_prob = cnn_model.predict(X_test_dl)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
    
    acc = accuracy_score(y_test, y_pred)
    sens = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    spec = tn / (tn + fp)
    
    print(f"--- CNN Evaluation ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Sensitivity: {sens:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"ROC-AUC: {auc:.4f}")


if __name__ == "__main__":
    main()

