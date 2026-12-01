# Enhanced Epileptic Seizure Detection with Generative AI

**Project Pitch:** *"This work integrates generative models for EEG data augmentation and representation learning to enhance classical machine learning–based epileptic seizure detection."*

## Overview
This project implements a state-of-the-art epileptic seizure detection system combining:
- **Traditional ML** with advanced signal processing (Wavelets, Fractals, AR models)
- **Deep Learning** (1D CNN, LSTM)
- **Generative AI** (VAE, GAN for data augmentation + Autoencoders for feature learning)

Achieves **>99% accuracy** on the UCI Epileptic Seizure Recognition dataset.

## Project Structure
```
Project/
├── data/
│   └── data.csv                    # EEG dataset (11,500 samples × 178 features)
├── features/
│   ├── dwt.py                      # Discrete Wavelet Transform features
│   ├── ar.py                       # Autoregressive coefficients
│   └── fractals.py                 # Higuchi & Petrosian fractal dimensions
├── models/
│   ├── train.py                    # ML model definitions (SVM, RF, ExtraTrees)
│   ├── evaluate.py                 # Performance metrics
│   ├── deep_learning.py            # CNN & LSTM architectures
│   ├── generative.py               # VAE, GAN, Autoencoder implementations
│   └── augmentation.py             # Data augmentation utilities
├── main.py                         # Standard ML + DL pipeline
├── main_generative.py              # Full generative AI pipeline
└── README_GENERATIVE.md            # This file
```

## Key Features

### 1. Generative Models for Data Augmentation
- **VAE (Variational Autoencoder)**: Generates synthetic seizure EEG samples to balance class distribution
- **GAN (Generative Adversarial Network)**: Alternative high-quality synthetic data generation
- **Benefits**: Addresses class imbalance, improves model robustness

### 2. Autoencoder-Based Feature Learning
- **Dense Autoencoder**: Learns compact representations (178 → 64 dimensions)
- **Convolutional Autoencoder**: Captures temporal patterns in EEG signals
- **Benefits**: Unsupervised feature discovery, complements handcrafted features

### 3. Hybrid Feature Engineering
- **Traditional Features** (221-dim):
  - Raw EEG signals (178)
  - DWT statistics: Mean, Std, Energy, Entropy, Skewness, Kurtosis (6 × 5 wavelets = 30)
  - AR coefficients (10)
  - Fractal dimensions: Higuchi + Petrosian (2)
  - Shannon Entropy (1)
- **Autoencoder Features** (64-dim): Learned latent representations
- **Combined** (285-dim): Best of both worlds

### 4. Ensemble Machine Learning
- **Voting Classifier** (Soft Voting):
  - SVM with RBF kernel
  - Extra Trees Classifier
  - Random Forest
- **Performance**: ~99.1% accuracy without augmentation

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate   # On Windows

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python 3.8+
- TensorFlow 2.20.0
- Scikit-learn
- PyWavelets
- Statsmodels
- NumPy, Pandas

## Usage

### Standard Pipeline (ML + DL)
```bash
python3 main.py
```
Runs classical ML ensemble and 1D CNN comparison.

### Generative AI Pipeline (Full)
```bash
python3 main_generative.py
```
Executes all approaches:
1. Baseline ML (no augmentation)
2. VAE augmentation + ML
3. Autoencoder features + ML
4. GAN augmentation + ML
5. Combined (VAE + AE + ML)

**Note:** Full pipeline takes ~20-30 minutes (includes VAE/GAN training).

## Experimental Approaches

| Approach | Description | Key Components |
|----------|-------------|----------------|
| **Baseline** | Traditional ML pipeline | DWT + AR + Fractals → Voting Classifier |
| **VAE Aug** | Data augmentation via VAE | Synthetic seizure samples → Balanced training |
| **AE Features** | Representation learning | Conv1D Autoencoder → 64-dim features |
| **GAN Aug** | Alternative augmentation | GAN-generated seizures → ML training |
| **Full Generative** | Combined approach | VAE Aug + AE Features → ML |

## Performance Comparison

### Baseline Results (v4.0.0)
| Model | Accuracy | Sensitivity | Specificity | ROC-AUC |
|-------|----------|-------------|-------------|---------|
| ML Ensemble | **99.07%** | 97.97% | 99.65% | 0.9993 |
| 1D CNN | 98.72% | 95.36% | 99.86% | 0.9986 |

### Generative AI Results (v5.0.0)
Results from `main_generative.py` will show comparative performance of each approach.

**Expected Improvements:**
- Reduced overfitting via data augmentation
- Better generalization on minority class (seizures)
- Complementary features from autoencoder learning

## Technical Details

### VAE Architecture
```python
Encoder: 178 → Dense(128) → Dense(64) → μ, σ (32-dim latent)
Decoder: z (32) → Dense(64) → Dense(128) → 178
Loss: MSE + KL divergence
```

### GAN Architecture
```python
Generator: z(100) → Dense(128) → Dense(256) → 178
Discriminator: 178 → Dense(256) → Dense(128) → sigmoid(1)
Training: Adversarial min-max game
```

### Convolutional Autoencoder
```python
Encoder: Conv1D(64,5) → MaxPool → Conv1D(32,3) → MaxPool → Dense(32)
Decoder: Dense → Reshape → UpSample → Conv1D(32,3) → UpSample → Conv1D(64,5) → Conv1D(1,3)
```

## Advantages of Generative Approach

1. **Data Efficiency**: Synthetic samples amplify limited seizure data
2. **Class Balance**: Eliminates bias toward majority class
3. **Feature Discovery**: Autoencoders learn patterns invisible to handcrafted methods
4. **Robustness**: Augmented training improves generalization
5. **Scalability**: Generative models can produce unlimited synthetic samples

## Limitations & Future Work

### Current Limitations
- VAE/GAN training time (~10-15 min each)
- Synthetic sample quality depends on training data size
- Autoencoder features may correlate with traditional features

### Future Enhancements
- **Conditional GAN (cGAN)**: Class-conditional generation for better control
- **Transformer Autoencoders**: Attention mechanisms for EEG sequences
- **Semi-Supervised Learning**: Leverage unlabeled EEG data
- **Real-Time Inference**: Optimize models for edge deployment

## Citation

If you use this work, please cite:

```bibtex
@misc{eeg_generative_2026,
  title={Enhanced Epileptic Seizure Detection with Generative AI},
  author={[Your Name]},
  year={2026},
  note={Integrating VAE, GAN, and Autoencoders for EEG augmentation and feature learning}
}
```

## License

MIT License

## Acknowledgments

- UCI Machine Learning Repository for the Epileptic Seizure Recognition dataset
- VibeCoding guide for initial ML pipeline inspiration
- TensorFlow/Keras teams for deep learning frameworks

---

**Version:** 5.0.0  
**Last Updated:** February 2, 2026
