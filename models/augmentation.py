"""
Utility functions for data augmentation using generative models
"""

import numpy as np
from sklearn.utils import class_weight


def augment_minority_class(X_train, y_train, generator_model, augmentation_ratio=0.5):
    """
    Augment minority class (seizure) using trained generative model
    
    Args:
        X_train: Training data
        y_train: Training labels
        generator_model: Trained VAE or GAN generator
        augmentation_ratio: Ratio of synthetic samples to original minority samples
    
    Returns:
        X_augmented, y_augmented: Augmented dataset
    """
    # Identify minority class
    unique, counts = np.unique(y_train, return_counts=True)
    minority_class = unique[np.argmin(counts)]
    minority_count = np.min(counts)
    
    print(f"Original class distribution: {dict(zip(unique, counts))}")
    print(f"Minority class: {minority_class} with {minority_count} samples")
    
    # Generate synthetic samples
    n_synthetic = int(minority_count * augmentation_ratio)
    
    if hasattr(generator_model, 'generate'):
        # VAE or custom generator
        synthetic_samples = generator_model.generate(n_synthetic)
    else:
        # GAN generator
        noise = np.random.normal(0, 1, (n_synthetic, generator_model.input_shape[1]))
        synthetic_samples = generator_model.predict(noise, verbose=0)
    
    # Combine original and synthetic data
    X_augmented = np.vstack([X_train, synthetic_samples])
    y_augmented = np.hstack([y_train, np.full(n_synthetic, minority_class)])
    
    print(f"Generated {n_synthetic} synthetic samples")
    print(f"New class distribution: {dict(zip(*np.unique(y_augmented, return_counts=True)))}")
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(X_augmented))
    return X_augmented[shuffle_idx], y_augmented[shuffle_idx]


def train_class_specific_vae(X_train, y_train, target_class=1, epochs=100, latent_dim=32):
    """
    Train VAE on specific class for targeted augmentation
    
    Args:
        X_train: Training data
        y_train: Training labels
        target_class: Class to train VAE on (default 1 = seizure)
        epochs: Training epochs
        latent_dim: Latent dimension
    
    Returns:
        Trained VAE model
    """
    from models.generative import create_vae
    
    # Filter data for target class
    X_class = X_train[y_train == target_class]
    print(f"Training VAE on {len(X_class)} samples from class {target_class}")
    
    # Create and train VAE
    vae = create_vae(input_dim=X_class.shape[1], latent_dim=latent_dim)
    
    history = vae.fit(
        X_class, X_class,
        epochs=epochs,
        batch_size=32,
        validation_split=0.1,
        verbose=0
    )
    
    final_loss = history.history['loss'][-1]
    print(f"VAE training complete. Final loss: {final_loss:.4f}")
    
    return vae


def train_class_specific_gan(X_train, y_train, target_class=1, epochs=50, latent_dim=100):
    """
    Train GAN on specific class for targeted augmentation
    
    Args:
        X_train: Training data (scaled)
        y_train: Training labels
        target_class: Class to train GAN on (default 1 = seizure)
        epochs: Training epochs
        latent_dim: Latent dimension
    
    Returns:
        Trained GAN generator
    """
    from models.generative import SeizureGAN
    
    # Filter data for target class
    X_class = X_train[y_train == target_class]
    print(f"Training GAN on {len(X_class)} samples from class {target_class}")
    
    # Create and train GAN
    gan = SeizureGAN(latent_dim=latent_dim, signal_dim=X_class.shape[1])
    gan.train(X_class, epochs=epochs, batch_size=32, verbose=True)
    
    return gan.generator


def create_balanced_dataset(X_train, y_train, method='vae', epochs=50):
    """
    Create balanced dataset using generative models
    
    Args:
        X_train: Training data (scaled)
        y_train: Training labels
        method: 'vae' or 'gan'
        epochs: Training epochs
    
    Returns:
        X_balanced, y_balanced: Balanced dataset
    """
    unique, counts = np.unique(y_train, return_counts=True)
    max_count = np.max(counts)
    minority_class = unique[np.argmin(counts)]
    minority_count = np.min(counts)
    
    augmentation_ratio = (max_count - minority_count) / minority_count
    
    print(f"\n=== Creating Balanced Dataset using {method.upper()} ===")
    
    if method == 'vae':
        generator = train_class_specific_vae(
            X_train, y_train, 
            target_class=minority_class, 
            epochs=epochs
        )
    elif method == 'gan':
        generator = train_class_specific_gan(
            X_train, y_train,
            target_class=minority_class,
            epochs=epochs
        )
    else:
        raise ValueError("method must be 'vae' or 'gan'")
    
    X_balanced, y_balanced = augment_minority_class(
        X_train, y_train, 
        generator, 
        augmentation_ratio=augmentation_ratio
    )
    
    return X_balanced, y_balanced
