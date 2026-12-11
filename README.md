# Breast Cancer Classification Baseline (`scikit-learn`)

A minimal, reproducible binary classification workflow comparing a scaled `LogisticRegression` baseline against `RandomForestClassifier` on `sklearn.datasets.load_breast_cancer`.

## Key Practices
- **Stratified Split & Reproducibility:** Uses `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.
- **Leakage Prevention:** Uses `sklearn.pipeline.Pipeline` so scaling is fit strictly on training folds/data.
- **Evaluation:** Compares models using `F1-score`, `Accuracy`, and `confusion_matrix`.

## Results (Test Set: 114 samples)
| Model | F1-Score | Accuracy | Confusion Matrix `[TN, FP; FN, TP]` |
| :--- | :---: | :---: | :---: |
| `LogisticRegression` (with `StandardScaler`) | `0.9861` | `0.9825` | `[[41, 1], [1, 71]]` |
| `RandomForestClassifier` | `0.9655` | `0.9561` | `[[39, 3], [2, 70]]` |

## How to Run
```bash
pip install -r requirements.txt
python model.py
