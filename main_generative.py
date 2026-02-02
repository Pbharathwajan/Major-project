"""
Enhanced Pipeline with Generative AI:
1. VAE/GAN for data augmentation
2. Autoencoder-based feature extraction
3. Comparison of all approaches
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from features.dwt import process_dwt
from features.ar import process_ar
from features.fractals import process_fractals
from models.train import get_models, get_voting_classifier
from models.evaluate import evaluate_model
from models.deep_learning import create_cnn_model
from models.generative import create_vae, SeizureGAN, create_autoencoder, create_conv_autoencoder, extract_autoencoder_features
from models.augmentation import create_balanced_dataset
import tensorflow as tf
import os


def extract_features(filepath):
    """Extract traditional engineered features"""
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
        
    target = df['y'].copy()
    y = np.where(target == 1, 1, 0)
    X_raw = df.drop(columns=['y'])
    
    print("Extracting DWT features (Parallel)...")
    X_dwt = process_dwt(X_raw) 
    
    print("Extracting AR features (Parallel)...")
    X_ar = process_ar(X_raw)

    print("Extracting Fractal Dimensions (Parallel)...")
    X_frac = process_fractals(X_raw)
    
    # Combined: Raw + DWT + AR + Fractals
    X_concat = np.hstack([X_raw.values, X_dwt, X_ar, X_frac])
    print(f"Combined feature shape: {X_concat.shape}")
    
    return X_raw.values, X_concat, y


def main():
    print("\n" + "="*80)
    print("ENHANCED EPILEPTIC SEIZURE DETECTION WITH GENERATIVE AI")
    print("="*80)
    
    data_path = 'data/data.csv'
    if not os.path.exists(data_path):
        print("Data file not found!")
        return
        
    X_raw, X_concat, y = extract_features(data_path)
    
    # Train/Test Split (stratified)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train_feat, X_test_feat, _, _ = train_test_split(
        X_concat, y, test_size=0.15, random_state=42, stratify=y
    )
    
    # Scale data
    scaler_raw = StandardScaler()
    X_train_raw_scaled = scaler_raw.fit_transform(X_train_raw)
    X_test_raw_scaled = scaler_raw.transform(X_test_raw)
    
    scaler_feat = StandardScaler()
    X_train_feat_scaled = scaler_feat.fit_transform(X_train_feat)
    X_test_feat_scaled = scaler_feat.transform(X_test_feat)
    
    results = {}
    
    # ========================================================================
    # BASELINE: Classical ML (No Augmentation)
    # ========================================================================
    print("\n" + "="*80)
    print("BASELINE: Classical ML (Voting Classifier - No Augmentation)")
    print("="*80)
    
    models = get_models()
    voting_clf_baseline = get_voting_classifier(models)
    voting_clf_baseline.fit(X_train_feat_scaled, y_train)
    results['ML_Baseline'] = evaluate_model(
        voting_clf_baseline, X_test_feat_scaled, y_test, 
        "Baseline ML (Voting Classifier)"
    )
    
    # ========================================================================
    # APPROACH 1: VAE Data Augmentation + Classical ML
    # ========================================================================
    print("\n" + "="*80)
    print("APPROACH 1: VAE-Based Data Augmentation")
    print("="*80)
    
    print("Training VAE on minority class (seizures)...")
    X_train_vae_aug, y_train_vae_aug = create_balanced_dataset(
        X_train_raw_scaled, y_train, 
        method='vae', 
        epochs=100
    )
    
    # Extract features from augmented data
    print("Extracting features from augmented dataset...")
    # For simplicity, we'll use the engineered features only on original data
    # and use raw features for synthetic samples (alternative: re-extract features)
    
    # Identify original vs synthetic indices
    n_original = len(X_train_raw_scaled)
    X_aug_original_feat = X_train_feat_scaled
    
    # For synthetic samples, we'll extract basic statistical features
    X_synthetic_raw = X_train_vae_aug[n_original:]
    y_synthetic = y_train_vae_aug[n_original:]
    
    # Simple feature extraction for synthetic data (mean, std, min, max per channel)
    synthetic_features = []
    for sample in X_synthetic_raw:
        features = [
            np.mean(sample), np.std(sample), 
            np.min(sample), np.max(sample),
            np.median(sample)
        ]
        synthetic_features.append(features)
    X_synthetic_feat = np.array(synthetic_features)
    
    # For fair comparison, let's use a simpler approach: train on raw augmented data
    scaler_vae = StandardScaler()
    X_train_vae_final = scaler_vae.fit_transform(X_train_vae_aug)
    
    models_vae = get_models()
    voting_clf_vae = get_voting_classifier(models_vae)
    
    print(f"Training ML model on VAE-augmented data ({len(X_train_vae_final)} samples)...")
    voting_clf_vae.fit(X_train_vae_final, y_train_vae_aug)
    
    X_test_vae_scaled = scaler_vae.transform(X_test_raw_scaled)
    results['ML_VAE_Aug'] = evaluate_model(
        voting_clf_vae, X_test_vae_scaled, y_test,
        "ML with VAE Augmentation"
    )
    
    # ========================================================================
    # APPROACH 2: Autoencoder Feature Extraction + Classical ML
    # ========================================================================
    print("\n" + "="*80)
    print("APPROACH 2: Autoencoder-Based Feature Learning")
    print("="*80)
    
    print("Training Convolutional Autoencoder for feature extraction...")
    X_train_ae = X_train_raw_scaled.reshape(-1, 178, 1)
    X_test_ae = X_test_raw_scaled.reshape(-1, 178, 1)
    
    encoder, decoder, autoencoder = create_conv_autoencoder(
        input_shape=(178, 1), 
        encoding_dim=64
    )
    
    early_stopping_ae = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        restore_best_weights=True
    )
    
    history_ae = autoencoder.fit(
        X_train_ae, X_train_ae,
        epochs=100,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stopping_ae],
        verbose=1
    )
    
    print("Extracting learned features...")
    X_train_ae_features = extract_autoencoder_features(encoder, X_train_ae)
    X_test_ae_features = extract_autoencoder_features(encoder, X_test_ae)
    
    # Combine autoencoder features with traditional features
    X_train_hybrid = np.hstack([X_train_feat_scaled, X_train_ae_features])
    X_test_hybrid = np.hstack([X_test_feat_scaled, X_test_ae_features])
    
    print(f"Hybrid feature shape: {X_train_hybrid.shape}")
    
    models_ae = get_models()
    voting_clf_ae = get_voting_classifier(models_ae)
    
    print("Training ML model on Autoencoder + Traditional features...")
    voting_clf_ae.fit(X_train_hybrid, y_train)
    results['ML_AE_Features'] = evaluate_model(
        voting_clf_ae, X_test_hybrid, y_test,
        "ML with Autoencoder Features"
    )
    
    # ========================================================================
    # APPROACH 3: GAN Data Augmentation + Classical ML
    # ========================================================================
    print("\n" + "="*80)
    print("APPROACH 3: GAN-Based Data Augmentation")
    print("="*80)
    
    print("Training GAN on minority class (seizures)...")
    X_train_gan_aug, y_train_gan_aug = create_balanced_dataset(
        X_train_raw_scaled, y_train,
        method='gan',
        epochs=50
    )
    
    scaler_gan = StandardScaler()
    X_train_gan_final = scaler_gan.fit_transform(X_train_gan_aug)
    
    models_gan = get_models()
    voting_clf_gan = get_voting_classifier(models_gan)
    
    print(f"Training ML model on GAN-augmented data ({len(X_train_gan_final)} samples)...")
    voting_clf_gan.fit(X_train_gan_final, y_train_gan_aug)
    
    X_test_gan_scaled = scaler_gan.transform(X_test_raw_scaled)
    results['ML_GAN_Aug'] = evaluate_model(
        voting_clf_gan, X_test_gan_scaled, y_test,
        "ML with GAN Augmentation"
    )
    
    # ========================================================================
    # APPROACH 4: Full Pipeline (VAE Aug + AE Features + ML)
    # ========================================================================
    print("\n" + "="*80)
    print("APPROACH 4: Combined Generative Approach (VAE Aug + AE Features)")
    print("="*80)
    
    # Use VAE augmented data with autoencoder feature extraction
    X_train_vae_ae = X_train_vae_aug.reshape(-1, 178, 1)
    X_train_full_ae_features = extract_autoencoder_features(encoder, X_train_vae_ae)
    
    models_full = get_models()
    voting_clf_full = get_voting_classifier(models_full)
    
    print(f"Training ML on combined approach ({len(X_train_full_ae_features)} samples)...")
    voting_clf_full.fit(X_train_full_ae_features, y_train_vae_aug)
    results['ML_Full_Generative'] = evaluate_model(
        voting_clf_full, X_test_ae_features, y_test,
        "ML with VAE Aug + AE Features"
    )
    
    # ========================================================================
    # FINAL COMPARISON
    # ========================================================================
    print("\n" + "="*80)
    print("FINAL RESULTS COMPARISON")
    print("="*80)
    print(f"\n{'Approach':<35} {'Accuracy':<12} {'Sensitivity':<12} {'ROC-AUC':<12}")
    print("-" * 80)
    
    for approach, metrics in results.items():
        if metrics:
            print(f"{approach:<35} {metrics.get('accuracy', 0):<12.4f} "
                  f"{metrics.get('sensitivity', 0):<12.4f} {metrics.get('roc_auc', 0):<12.4f}")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
