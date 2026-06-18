# Credit Card Fraud Detection

This project focuses on building a Machine Learning pipeline to detect fraudulent credit card transactions using an anonymized dataset. 

## Project Overview & Challenges
* **Extreme Data Imbalance:** The dataset is highly imbalanced, with normal transactions making up 99.83% of the data, while fraudulent transactions account for only 0.17%.
* **Objective:** To optimize the model to capture as many fraud cases as possible (maximizing Recall) while keeping false alarms at an acceptable business level.

## Methodology & Pipeline
1. **Data Preprocessing:** Standardized the `Amount` feature using `StandardScaler` to ensure numerical consistency across all input features.
2. **Handling Imbalance (SMOTE):** Applied **Synthetic Minority Over-sampling Technique (SMOTE)** strictly to the training set to achieve a 50/50 balanced class distribution.
3. **Model Training:** Trained a **Random Forest Classifier** (`n_estimators=50`) using parallel processing (`n_jobs=-1`) for efficient computation.
4. **Feature Importance Analysis:** Evaluated and plotted feature importance scores to detect which variables contribute the most to the model's decision-making process.

## Final Evaluation & Results (On Test Set)

### Confusion Matrix
```text
[[56850    14]
 [   17    81]]


Key Metrics
Recall (Sensitivity): 83% (Successfully detected 81 out of 98 actual fraud cases).

False Negatives: Reduced down to 17 (missed fraud cases).

False Positives: Only 14 normal transactions were flagged as fraud.


Business Justification
For financial fraud detection, Recall is the primary metric. Missing a fraudulent transaction (False Negative) costs the bank significantly more than running a quick manual verification on a false alarm (False Positive). Implementing SMOTE allowed the model to proactively catch critical fraud cases that a standard model would otherwise miss.

Saved Artifacts
The finalized pipeline objects have been serialized and saved for production readiness:

credit_card_fraud_model.pkl (Trained Random Forest Brain)

scaler.pkl (Fitted StandardScaler for incoming data transformation).
