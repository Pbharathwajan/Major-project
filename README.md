# Epileptic Seizure Detection with Feature Engineering and Generative AI

Binary seizure / non-seizure classification of single-channel EEG segments from the
[UCI Epileptic Seizure Recognition dataset](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition).
It combines hand-crafted signal features with a voting ensemble. It also adds generative
models (VAE, GAN, autoencoders) for data augmentation and representation learning.

## Results

These are the baseline voting ensemble's (SVM + Extra Trees + Random Forest) results on the held-out test set:

| Metric | Score |
|---|---|
| Accuracy | ~99.1% |
| Sensitivity (seizure recall) | ~98.0% |
| ROC-AUC | > 0.999 |

A 1D-CNN baseline reaches about 98.7% accuracy. [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md)
and [`docs/RESEARCH_ABSTRACT.md`](docs/RESEARCH_ABSTRACT.md) cover the generative-AI comparisons.

## Dataset

The dataset comes from 500 subjects (5 groups × 100 EEG recordings). Each 23.6-second recording is split into
1-second chunks of 178 samples, which gives **11,500 rows × 178 features**. The `y` column holds the label:
class 1 is a seizure, and classes 2–5 (tumor region, healthy region, eyes closed, eyes open)
are all treated as non-seizure. The data is included at `data/data.csv`.

## Method

- **Features** (`features/`):
  - Discrete Wavelet Transform statistics: mean, std, energy, skewness, kurtosis, entropy
  - Autoregressive coefficients
  - Higuchi and Petrosian fractal dimensions
- **Classical models** (`models/train.py`): SVM, Extra Trees, Random Forest, KNN, XGBoost, plus a soft-voting ensemble
- **Deep learning** (`models/deep_learning.py`): 1D CNN and LSTM
- **Generative AI** (`models/generative.py`, `models/augmentation.py`):
  - VAE and GAN that generate synthetic seizure samples to balance the classes
  - Dense and convolutional autoencoders for unsupervised feature extraction
- **Evaluation** (`models/evaluate.py`): accuracy, sensitivity, specificity, ROC-AUC

## Repository layout

```
main.py               Baseline pipeline: features → classical ML + CNN/LSTM
main_generative.py    Compares baseline vs VAE / GAN / autoencoder / combined
test_generative.py    Quick smoke test of the generative models
features/             DWT, AR and fractal feature extractors
models/               Training, evaluation, deep-learning and generative models
inference/predict.py  Template for single-sample inference
src/                  Earlier minimal pipeline (kept for reference)
scripts/              Data-exploration helper
data/data.csv         UCI Epileptic Seizure Recognition dataset
docs/                 Project summary, quick start, research abstract, spec, version history
```

## Getting started

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python3 main.py               # baseline pipeline
python3 test_generative.py    # check that the generative models build and train (fast)
python3 main_generative.py    # full generative-AI comparison (~30 min)
```

## Related

[mp2](https://github.com/Pbharathwajan/mp2) is the follow-up phase. It applies the same ideas to
multi-channel EEG from the CHB-MIT Scalp EEG Database.
