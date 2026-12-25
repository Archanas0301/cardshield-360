paste the photo line
# CardShield 360 — Credit Card Transaction Monitoring & Fraud Prevention

**Archana Swaminathan** · Banking Operations Analyst · Chennai, India
Portfolio (1-minute video): https://archanas0301.github.io/Archana%20Portfolio.html

## The problem
Card fraud is rare compared with genuine spending, so monitoring teams must
spot unusual transactions without blocking good customers or flooding
analysts with false alerts. CardShield 360 demonstrates that workflow end
to end: explore transaction data → score fraud risk → review by risk band.

## Tools
Python · Google Colab · Kaggle · Streamlit · GitHub
(pandas, NumPy, scikit-learn, matplotlib)

## Data
- **Intended dataset:** Kaggle *Credit Card Fraud Detection*
  (ULB / Worldline) — https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  Download `creditcard.csv` from Kaggle (free account) and place it in this
  folder. The code detects it automatically.
- **Demo fallback:** if `creditcard.csv` is not present, the code generates
  clearly-labelled **synthetic demo data** (20,000 transactions, ~0.6%
  fraud, seed 42) with the same structure, so the pipeline runs anywhere.
  **Synthetic metrics are for demonstration only and are never presented as
  real/Kaggle results.**

## How it works (algorithm)
1. **Collect** — load Kaggle `creditcard.csv`, or synthetic demo data.
2. **Clean** — check missing values/duplicates; log-transform `Amount`
   (amounts are heavily skewed); standardise features.
3. **Explore** — class balance, amount by class (fraud is a tiny minority:
   this imbalance is the core difficulty).
4. **Split** — stratified 80/20 train/test so both sets keep the fraud rate.
5. **Model** — logistic regression with class weighting (rare fraud class
   up-weighted, otherwise the model learns to predict "never fraud").
   Colab notebook also shows the scikit-learn version.
6. **Evaluate properly** — precision, recall, F1 and ROC-AUC.
   Accuracy alone is misleading: predicting "never fraud" already scores
   >99% on imbalanced data.
7. **Threshold trade-off** — a low threshold catches more fraud (high
   recall) but creates many false alerts (low precision) = more analyst
   workload and customer friction. A high threshold is the opposite.
   Choosing the threshold is an operations decision, not just a maths one.
8. **Review queue** — every transaction gets a risk score and band
   (Low / Medium / High) for analyst review, shown in the Streamlit app.

## Run it
```bash
pip install -r requirements.txt
python analysis.py        # writes outputs/: metrics.json, charts, scored sample
streamlit run app.py      # dashboard
```
Or open `CardShield_360.ipynb` in **Google Colab**
(colab.research.google.com → Upload notebook) and run all cells.

## Demo run results (SYNTHETIC data — not Kaggle)
From `python analysis.py` on the synthetic demo set (seed 42):
- 20,000 transactions, 119 fraud (0.595%); test set 3,999 rows, 23 fraud
- ROC-AUC **0.993**
- Best-F1 threshold 0.95: precision 0.92, recall 0.52, F1 0.67
  (12 fraud caught, 1 false alert, 11 missed)
- Threshold 0.50: recall 0.96 (22/23 caught) but precision 0.08
  (271 false alerts) — the classic fraud-operations trade-off
- Median amount: legitimate ₹/$30.04 vs fraud 62.37 (synthetic units)

Re-run with the real Kaggle file to replace these with real-dataset results.

## Files
| File | Purpose |
|---|---|
| `CardShield_360.ipynb` | Colab-ready notebook, step-by-step with explanations |
| `analysis.py` | Standalone pipeline (pandas/NumPy/matplotlib only) |
| `app.py` | Streamlit dashboard: KPIs, charts, risk review queue |
| `requirements.txt` | Dependencies |
| `outputs/` | metrics.json, EDA/ROC/confusion charts, scored sample |

## Background
Built from hands-on banking operations experience at HCL Technologies
(credit card transaction processing, reconciliation, exception and dispute
handling, 40+ transactions daily at over 99% accuracy) plus MSc Mathematics
and Certified Investment Banking Operations (Imarticus Learning).
Related research interest: cryptography applied to credit card security and
fraud prevention (thesis in preparation).
