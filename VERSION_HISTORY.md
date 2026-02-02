# Project Version History

## v3.0.0: State-of-the-Art Optimization (Current)
**Goal:** Achieve >99% Accuracy under user request.

### Changes & Methods
1.  **Literature Research:**
    *   Analyzed state-of-the-art papers for UCI Epileptic Seizure dataset.
    *   Identified that **Fractal Dimensions** (Non-linear dynamics) and **Entropy** are critical for distinguishing seizure activity from normal EEG signals.
2.  **Advanced Feature Extraction:**
    *   Implemented **Higuchi Fractal Dimension (HFD)**: Measures signal complexity/roughness.
    *   Implemented **Petrosian Fractal Dimension (PFD)**: Measures signal jaggedness.
    *   Enhanced **DWT**: Added Shannon Entropy, Skewness, and Kurtosis to the existing wavelet statistics.
3.  **Model Optimization:**
    *   Implemented a **Voting Classifier (Soft Voting)** combining the strengths of SVM (RBF), Extra Trees, and Random Forest.
    *   **Mistake/Correction**: Initially tried to optimize PCA components (40, 50, 60), but discovered that **removing PCA completely** and using all 221 extracted features yielded the highest accuracy. The feature set was robust enough that dimensionality reduction was removing valuable information.
4.  **Results:**
    *   **Accuracy:** ~99.1%
    *   **Sensitivity:** ~98.0%
    *   **ROC-AUC:** >0.999

---

## v2.0.0: Guide-Based Implementation
**Goal:** Re-implement based on "VibeCoding Epileptic Seizure ML Guide".

### Changes & Methods
1.  **Restructuring:**
    *   Organized project into `data/`, `features/`, `models/`, `inference/`.
    *   Modularized code (separate files for DWT, AR, Training).
2.  **Feature Engineering:**
    *   Implemented **Discrete Wavelet Transform (DWT)** (Mean, Std, Energy).
    *   Implemented **Autoregressive (AR)** coefficients (Order 10).
    *   Applied **PCA** to reduce dimensions to 72 components as per guide.
3.  **Models:**
    *   Added Extreme Random Trees and XGBoost.
    *   **Issue:** XGBoost library failed to load due to missing system dependency (`libomp`).
    *   **Fix:** Added fallback logic to skip XGBoost and proceed with other models.
4.  **Results:**
    *   **Accuracy:** ~98.4% (SVM RBF)
    *   **Observation:** Significant improvement over v1.0, largely due to DWT/AR features.

---

## v1.0.0: Initial Implementation
**Goal:** Basic implementation of the project spec.

### Changes & Methods
1.  **Setup:**
    *   Created virtual environment and requirements.
    *   Data loading and cleaning.
2.  **Preprocessing:**
    *   Converted multi-class problem (1-5) to Binary Classification (Seizure vs Non-Seizure).
    *   Standard Scaling.
3.  **Models:**
    *   Logistic Regression, Random Forest, SVM, KNN.
4.  **Results:**
    *   **Accuracy:** ~97.6% (Random Forest).
    *   **Limitations:** Relied mostly on raw data values, missing the frequency/time-frequency characteristics of EEG data.
