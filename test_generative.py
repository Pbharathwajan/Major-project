"""
Quick test of generative models on a small subset of data
Validates VAE, GAN, and Autoencoder functionality
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from models.generative import create_vae, SeizureGAN, create_autoencoder, create_conv_autoencoder, extract_autoencoder_features
import tensorflow as tf

print("="*80)
print("GENERATIVE MODELS VALIDATION TEST")
print("="*80)

# Load small subset of data
print("\n1. Loading sample data...")
df = pd.read_csv('data/data.csv')
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

y = np.where(df['y'] == 1, 1, 0)
X = df.drop(columns=['y']).values

# Use first 1000 samples for quick test
X_sample = X[:1000]
y_sample = y[:1000]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sample)

seizure_samples = X_scaled[y_sample == 1]
print(f"   Total samples: {len(X_sample)}")
print(f"   Seizure samples: {len(seizure_samples)}")
print(f"   Feature dimension: {X_scaled.shape[1]}")

# Test 1: VAE
print("\n2. Testing VAE...")
vae = create_vae(input_dim=178, latent_dim=16)
print("   Training VAE (20 epochs)...")
history = vae.fit(
    seizure_samples, seizure_samples,
    epochs=20,
    batch_size=16,
    validation_split=0.1,
    verbose=0
)
print(f"   ✓ VAE trained. Final loss: {history.history['loss'][-1]:.4f}")

# Generate synthetic samples
synthetic_vae = vae.generate(50)
print(f"   ✓ Generated {len(synthetic_vae)} synthetic samples")
print(f"   Synthetic sample shape: {synthetic_vae.shape}")
print(f"   Mean: {synthetic_vae.mean():.4f}, Std: {synthetic_vae.std():.4f}")

# Test 2: GAN
print("\n3. Testing GAN...")
gan = SeizureGAN(latent_dim=50, signal_dim=178)
print("   Training GAN (30 epochs)...")
gan.train(seizure_samples, epochs=30, batch_size=16, verbose=False)
print(f"   ✓ GAN trained")

# Generate synthetic samples
synthetic_gan = gan.generate(50)
print(f"   ✓ Generated {len(synthetic_gan)} synthetic samples")
print(f"   Synthetic sample shape: {synthetic_gan.shape}")
print(f"   Mean: {synthetic_gan.mean():.4f}, Std: {synthetic_gan.std():.4f}")

# Test 3: Dense Autoencoder
print("\n4. Testing Dense Autoencoder...")
encoder, decoder, autoencoder = create_autoencoder(input_dim=178, encoding_dim=32)
print("   Training Autoencoder (30 epochs)...")
history_ae = autoencoder.fit(
    X_scaled, X_scaled,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    verbose=0
)
print(f"   ✓ Autoencoder trained. Final loss: {history_ae.history['loss'][-1]:.4f}")

# Extract features
ae_features = extract_autoencoder_features(encoder, X_scaled)
print(f"   ✓ Extracted features shape: {ae_features.shape}")
print(f"   Feature mean: {ae_features.mean():.4f}, Std: {ae_features.std():.4f}")

# Test reconstruction
reconstructed = autoencoder.predict(X_scaled[:10], verbose=0)
reconstruction_error = np.mean((X_scaled[:10] - reconstructed) ** 2)
print(f"   Reconstruction MSE: {reconstruction_error:.6f}")

# Test 4: Convolutional Autoencoder
print("\n5. Testing Convolutional Autoencoder...")
X_reshaped = X_scaled.reshape(-1, 178, 1)
conv_encoder, conv_decoder, conv_autoencoder = create_conv_autoencoder(
    input_shape=(178, 1), 
    encoding_dim=32
)
print("   Training Conv Autoencoder (30 epochs)...")
history_cae = conv_autoencoder.fit(
    X_reshaped, X_reshaped,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    verbose=0
)
print(f"   ✓ Conv Autoencoder trained. Final loss: {history_cae.history['loss'][-1]:.4f}")

# Extract features
conv_ae_features = extract_autoencoder_features(conv_encoder, X_reshaped)
print(f"   ✓ Extracted features shape: {conv_ae_features.shape}")
print(f"   Feature mean: {conv_ae_features.mean():.4f}, Std: {conv_ae_features.std():.4f}")

# Summary
print("\n" + "="*80)
print("VALIDATION SUMMARY")
print("="*80)
print("✓ VAE: Successfully trained and generated synthetic samples")
print("✓ GAN: Successfully trained and generated synthetic samples")
print("✓ Dense Autoencoder: Successfully trained and extracted features")
print("✓ Conv Autoencoder: Successfully trained and extracted features")
print("\nAll generative models are working correctly!")
print("="*80)
