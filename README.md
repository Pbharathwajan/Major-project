# Epileptic Seizure Detection (VibeCoding Implementation)

This project implements an advanced Machine Learning pipeline for Epileptic Seizure Detection based on the VibeCoding Guide. It uses DWT, AR coefficients, and PCA for feature extraction, followed by ensemble learning.

## Project Structure
- `data/`: Contains `data.csv`.
- `features/`: Feature extraction modules.
  - `dwt.py`: Discrete Wavelet Transform features.
  - `ar.py`: Autoregressive coefficients.
- `models/`: Model training and evaluation.
  - `train.py`: Definitions for SVM, ExtraTrees, RandomForest, etc.
  - `evaluate.py`: Performance metrics (Accuracy, Sensitivity, Specificity, ROC-AUC).
  - `tune.py`: Hyperparameter tuning.
- `inference/`: Inference scripts.
- `main.py`: Main pipeline execution.

## Requirements
- Python 3
- `pandas`, `numpy`, `scikit-learn`
- `PyWavelets`
- `statsmodels`
- `xgboost` (optional)

## Performance
The pipeline achieves high accuracy and sensitivity on the test set:
- **Best Model**: SVM (RBF Kernel)
- **Accuracy**: ~98.4%
- **Sensitivity (Seizure Detection)**: ~97.0%
- **ROC-AUC**: > 0.99

## Usage
1. Setup environment:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   python3 main.py
   ```

