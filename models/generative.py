"""
Generative Models for EEG Data Augmentation and Feature Learning
- VAE (Variational Autoencoder) for data augmentation
- GAN (Generative Adversarial Network) for synthetic seizure generation
- Autoencoder for unsupervised feature extraction
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


# ==================== VAE for Data Augmentation ====================

class VAE(keras.Model):
    """Variational Autoencoder for EEG signal generation"""
    
    def __init__(self, input_dim=178, latent_dim=32):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        
        # Encoder
        self.encoder = keras.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
        ])
        
        self.z_mean = layers.Dense(latent_dim)
        self.z_log_var = layers.Dense(latent_dim)
        
        # Decoder
        self.decoder = keras.Sequential([
            layers.Input(shape=(latent_dim,)),
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(input_dim, activation='linear')
        ])
    
    def sample(self, z_mean, z_log_var):
        """Reparameterization trick"""
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
    
    def call(self, inputs):
        x = self.encoder(inputs)
        z_mean = self.z_mean(x)
        z_log_var = self.z_log_var(x)
        z = self.sample(z_mean, z_log_var)
        reconstructed = self.decoder(z)
        
        # Add KL divergence loss
        kl_loss = -0.5 * tf.reduce_mean(
            z_log_var - tf.square(z_mean) - tf.exp(z_log_var) + 1
        )
        self.add_loss(kl_loss)
        
        return reconstructed
    
    def generate(self, n_samples):
        """Generate synthetic EEG samples"""
        z = tf.random.normal(shape=(n_samples, self.latent_dim))
        return self.decoder(z).numpy()


def create_vae(input_dim=178, latent_dim=32):
    """Create and compile VAE model"""
    vae = VAE(input_dim=input_dim, latent_dim=latent_dim)
    vae.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    return vae


# ==================== GAN for Data Augmentation ====================

def create_gan_generator(latent_dim=100, output_dim=178):
    """Generator network for GAN"""
    model = keras.Sequential([
        layers.Input(shape=(latent_dim,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(output_dim, activation='tanh')
    ], name='generator')
    return model


def create_gan_discriminator(input_dim=178):
    """Discriminator network for GAN"""
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ], name='discriminator')
    return model


class SeizureGAN:
    """GAN for generating synthetic seizure EEG data"""
    
    def __init__(self, latent_dim=100, signal_dim=178):
        self.latent_dim = latent_dim
        self.signal_dim = signal_dim
        
        self.generator = create_gan_generator(latent_dim, signal_dim)
        self.discriminator = create_gan_discriminator(signal_dim)
        
        self.g_optimizer = keras.optimizers.Adam(1e-4)
        self.d_optimizer = keras.optimizers.Adam(1e-4)
        
        self.loss_fn = keras.losses.BinaryCrossentropy()
    
    @tf.function
    def train_step(self, real_signals):
        batch_size = tf.shape(real_signals)[0]
        
        # Train Discriminator
        noise = tf.random.normal([batch_size, self.latent_dim])
        
        with tf.GradientTape() as tape:
            fake_signals = self.generator(noise, training=True)
            real_output = self.discriminator(real_signals, training=True)
            fake_output = self.discriminator(fake_signals, training=True)
            
            d_loss_real = self.loss_fn(tf.ones_like(real_output), real_output)
            d_loss_fake = self.loss_fn(tf.zeros_like(fake_output), fake_output)
            d_loss = d_loss_real + d_loss_fake
        
        d_gradients = tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.d_optimizer.apply_gradients(zip(d_gradients, self.discriminator.trainable_variables))
        
        # Train Generator
        noise = tf.random.normal([batch_size, self.latent_dim])
        
        with tf.GradientTape() as tape:
            fake_signals = self.generator(noise, training=True)
            fake_output = self.discriminator(fake_signals, training=True)
            g_loss = self.loss_fn(tf.ones_like(fake_output), fake_output)
        
        g_gradients = tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(zip(g_gradients, self.generator.trainable_variables))
        
        return d_loss, g_loss
    
    def train(self, real_data, epochs=50, batch_size=64, verbose=True):
        """Train the GAN"""
        dataset = tf.data.Dataset.from_tensor_slices(real_data).shuffle(1000).batch(batch_size)
        
        for epoch in range(epochs):
            d_losses, g_losses = [], []
            
            for real_batch in dataset:
                d_loss, g_loss = self.train_step(real_batch)
                d_losses.append(d_loss.numpy())
                g_losses.append(g_loss.numpy())
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - D Loss: {np.mean(d_losses):.4f}, G Loss: {np.mean(g_losses):.4f}")
    
    def generate(self, n_samples):
        """Generate synthetic EEG samples"""
        noise = tf.random.normal([n_samples, self.latent_dim])
        return self.generator(noise, training=False).numpy()


# ==================== Autoencoder for Feature Extraction ====================

def create_autoencoder(input_dim=178, encoding_dim=64):
    """
    Autoencoder for unsupervised feature learning from EEG signals
    Returns: encoder, decoder, autoencoder
    """
    # Encoder
    encoder_input = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, activation='relu')(encoder_input)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(encoding_dim, activation='relu')(x)
    encoded = layers.BatchNormalization()(x)
    
    encoder = keras.Model(encoder_input, encoded, name='encoder')
    
    # Decoder
    decoder_input = layers.Input(shape=(encoding_dim,))
    x = layers.Dense(128, activation='relu')(decoder_input)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    decoded = layers.Dense(input_dim, activation='linear')(x)
    
    decoder = keras.Model(decoder_input, decoded, name='decoder')
    
    # Autoencoder
    autoencoder_input = layers.Input(shape=(input_dim,))
    encoded_repr = encoder(autoencoder_input)
    reconstructed = decoder(encoded_repr)
    autoencoder = keras.Model(autoencoder_input, reconstructed, name='autoencoder')
    
    autoencoder.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return encoder, decoder, autoencoder


def create_conv_autoencoder(input_shape=(178, 1), encoding_dim=32):
    """
    Convolutional Autoencoder for learning temporal patterns in EEG
    Better suited for time-series data than dense autoencoder
    """
    # Encoder
    encoder_input = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 5, activation='relu', padding='same')(encoder_input)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding='same')(x)
    
    x = layers.Conv1D(32, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding='same')(x)
    
    x = layers.Flatten()(x)
    encoded = layers.Dense(encoding_dim, activation='relu')(x)
    
    encoder = keras.Model(encoder_input, encoded, name='conv_encoder')
    
    # Decoder
    decoder_input = layers.Input(shape=(encoding_dim,))
    x = layers.Dense(45 * 32, activation='relu')(decoder_input)  # 178/2/2 ≈ 45
    x = layers.Reshape((45, 32))(x)
    
    x = layers.Conv1D(32, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.UpSampling1D(2)(x)
    
    x = layers.Conv1D(64, 5, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.UpSampling1D(2)(x)
    
    # Adjust to exact output shape
    decoded = layers.Conv1D(1, 3, activation='linear', padding='same')(x)
    decoded = layers.Cropping1D(cropping=(0, decoded.shape[1] - input_shape[0]))(decoded)
    
    decoder = keras.Model(decoder_input, decoded, name='conv_decoder')
    
    # Autoencoder
    autoencoder_input = layers.Input(shape=input_shape)
    encoded_repr = encoder(autoencoder_input)
    reconstructed = decoder(encoded_repr)
    autoencoder = keras.Model(autoencoder_input, reconstructed, name='conv_autoencoder')
    
    autoencoder.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return encoder, decoder, autoencoder


def extract_autoencoder_features(encoder, X_data):
    """
    Extract learned features from trained encoder
    Args:
        encoder: Trained encoder model
        X_data: Input data (N, features) or (N, timesteps, channels)
    Returns:
        Encoded features (N, encoding_dim)
    """
    return encoder.predict(X_data, verbose=0)
