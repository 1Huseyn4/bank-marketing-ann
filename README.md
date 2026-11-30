# Bank Marketing ANN

Predicts whether a bank customer will subscribe to a term deposit, so that calls can be prioritized.

## Data
[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing): 45,211 rows, 11.7% positive class.

## Approach
- Dropped `duration` to avoid data leakage
- Label and one-hot encoding, standard scaling (47 features)
- Stratified train / validation / test split (70 / 15 / 15)
- Logistic Regression baseline vs. ANN (64-32-1)
- Decision thresholds selected on the validation set

## Test results
| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.65 | 0.453 | 0.414 | 0.432 | 0.768 | 0.414 |
| ANN | 0.20 | 0.469 | 0.478 | 0.473 | 0.774 | 0.425 |

The ANN is only slightly better than the baseline.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `experiments.ipynb`: analysis, preprocessing, training, evaluation
- `prediction.ipynb`: single-customer prediction
- `app.py`: Streamlit app
![App screenshot](images/app.png)