# Fraud Detection ML

> **[🚀 Live Demo](#)** · Built by [Matheus Ambrozio](https://github.com/matheus-sinistra)

Production-grade credit card fraud detection system with full explainability and business cost optimization — built for the scale and constraints of real fintech systems.

---

## Problem

Fraud detection is a class imbalance problem with asymmetric costs: missing a fraud (~$150 loss) is far more expensive than a false positive (~$2 review cost). Optimizing for accuracy is wrong. This system optimizes for **business profit**.

## Approach

1. Baseline → Logistic Regression  
2. Gradient Boosting → XGBoost + LightGBM  
3. Imbalance strategies compared → SMOTE vs `class_weight` vs threshold tuning  
4. Threshold optimization via cost-benefit matrix  
5. Explainability → SHAP per transaction  

## Results

| Model | PR-AUC | F1 | Recall (Fraud) |
|---|---|---|---|
| Baseline (LogReg) | — | — | — |
| XGBoost | — | — | — |
| LightGBM | — | — | — |
| LightGBM + threshold opt. | — | — | — |

*Results populated after training run.*

**Business impact:** At optimal threshold, estimated $X saved per 1M transactions vs naive classifier.

## Tech Stack

- **Models:** XGBoost, LightGBM, scikit-learn
- **Imbalance:** imbalanced-learn (SMOTE), class_weight
- **Explainability:** SHAP
- **Validation:** StratifiedKFold (5-fold)
- **UI:** Streamlit

## How to Run

```bash
git clone https://github.com/matheus-sinistra/fraud-detection-ml
cd fraud-detection-ml
pip install -r requirements.txt

# Download data (requires Kaggle API key)
kaggle competitions download -c ieee-fraud-detection -p data/raw/

streamlit run app.py
```

## Project Structure

```
fraud-detection-ml/
├── data/              # Raw + processed data (not committed)
├── src/
│   ├── preprocessing.py    # Cleaning and encoding
│   ├── features.py         # Feature engineering
│   ├── models.py           # Training pipeline
│   ├── evaluation.py       # PR-AUC, cost matrix
│   └── explainability.py   # SHAP integration
├── notebooks/
│   ├── 01_eda.ipynb        # EDA with business framing
│   └── 02_modeling.ipynb   # Model comparison
├── app.py             # Streamlit: input transaction → fraud score + SHAP
└── requirements.txt
```

## What I Would Do With More Time

- Add online learning to adapt to concept drift
- Implement graph-based features (transaction networks)
- Build monitoring dashboard for model degradation
- A/B test threshold strategies on holdout period
- Add time-based validation split (not just random fold)
