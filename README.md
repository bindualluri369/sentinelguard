# SentinelGuard: Fraud Risk Scoring

A small machine learning app that scores a bank transaction for fraud risk and flags suspicious ones for manual review.

## How it works

1. **Data:** `train.py` uses the Kaggle credit card fraud dataset if `creditcard.csv` is in the folder. Otherwise it generates a synthetic dataset of 60,000 transactions with about 2% fraud.
2. **Imbalance:** fraud is rare, so the Random Forest uses balanced class weights.
3. **Threshold:** instead of the default 0.5, the alert threshold is chosen so that at least 80% of fraud is caught (recall of 0.80 or more).
4. **Evaluation:** the script prints precision, recall and a confusion matrix on a held-out 20% test set.
5. **App:** `app.py` (Streamlit) takes a transaction, shows its fraud score and says FLAGGED or Looks normal. It also shows which features matter most.

## Tech stack

Python, scikit-learn, pandas, joblib, Streamlit

## Run it locally

```
pip install scikit-learn pandas joblib streamlit
python train.py
streamlit run app.py
```

## Screenshots

![Normal transaction](screenshot1.png)
![Flagged transaction](screenshot2.png)

## Results

- Test set: 12,000 transactions (240 fraud)
- Fraud recall: 0.80 (192 of 240 frauds caught)
- Fraud precision: 1.00 (no false alarms on this synthetic data)
- Overall accuracy: 0.996
- Confusion matrix: 11,760 true negatives, 0 false positives, 48 missed frauds, 192 caught frauds

## Limitations

- The synthetic data is much easier to separate than real bank data, so the scores look better than they would in real life.
- There is no real-time API, drift monitoring or explainability (SHAP) yet.
- It scores one transaction at a time.

## What I learned
I learned how a machine learning model can detect fraud in bank transactions. Fraud is very rare, so a model that says "everything is normal" would still be 98% accurate. That is why accuracy alone is misleading, and why I looked at recall and a confusion matrix instead.
I also learned about the alert threshold. Lowering it catches more fraud but creates more false alarms, so I chose a threshold that catches at least 80% of fraud. Finally, I built a Streamlit page so that anyone can enter a transaction and see its fraud score. why accuracy is misleading on imbalanced data and why the threshold matters.

## Future improvements

- Train on the full Kaggle dataset
- Add SHAP explanations
- Serve the model with FastAPI
- Add drift monitoring
