# Epileptic Seizure Detection (VibeCoding Implementation)

This project implements an advanced Machine Learning pipeline for Epileptic Seizure Detection based on the VibeCoding Guide. It achieves **>99% Accuracy** using advanced feature extraction (Wavelet, Autoregressive, Fractals) and Ensemble Learning.

## Project Structure
- `data/`: Contains `data.csv`.
- `features/`: Feature extraction modules.
  - `dwt.py`: Discrete Wavelet Transform features (Mean, Std, Energy, Skew, Kurtosis, Entropy).
  - `ar.py`: Autoregressive coefficients.
  - `fractals.py`: Higuchi and Petrosian Fractal Dimensions.
- `models/`: Model training and evaluation.
  - `train.py`: Definitions for SVM, ExtraTrees, RandomForest, etc.
  - `evaluate.py`: Performance metrics (Accuracy, Sensitivity, Specificity, ROC-AUC).
- `main.py`: Main pipeline execution.

## Requirements
- Python 3
- `pandas`, `numpy`, `scikit-learn`
- `PyWavelets`
- `statsmodels`
- `xgboost` (optional)

## Performance
The pipeline achieves state-of-the-art results on the test set:
- **Best Model**: Voting Classifier (SVM + ExtraTrees + Random Forest)
- **Accuracy**: **~99.1%** (Exceeds 99% goal)
- **Sensitivity (Seizure Recall)**: **~98.0%**
- **ROC-AUC**: **> 0.999**

## Usage
1. Setup environment:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   python3 main.py
   ```

