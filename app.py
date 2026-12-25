"""
CardShield 360 - Streamlit dashboard
Run:  streamlit run app.py
Shows KPIs, charts and a risk-review queue from outputs/ (created by
analysis.py). If outputs are missing, it tells you to run analysis.py first.
All demo numbers come from SYNTHETIC data unless creditcard.csv (Kaggle)
was supplied - the data source is shown on screen at all times.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"

st.set_page_config(page_title="CardShield 360", page_icon="🛡️", layout="wide")
st.title("🛡️ CardShield 360")
st.caption("Credit card transaction monitoring & fraud prevention — "
           "Archana Swaminathan, Banking Operations Analyst")

metrics_file = OUT / "metrics.json"
if not metrics_file.exists():
    st.warning("No results yet. Run `python analysis.py` first, then refresh.")
    st.stop()

m = json.loads(metrics_file.read_text())
st.info(f"**Data source:** {m['data_source']}")

best = m["best_threshold_metrics"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions analysed", f"{m['rows_total']:,}")
c2.metric("Fraud cases", f"{m['fraud_total']:,} ({m['fraud_rate_pct']}%)")
c3.metric("ROC-AUC (test)", m["roc_auc"])
c4.metric("F1 @ best threshold", best["f1"],
          help=f"Threshold {best['threshold']}: precision {best['precision']}, "
               f"recall {best['recall']}")

st.subheader("Why accuracy is not the headline")
st.write(m["note"])
st.write(f"At threshold 0.50 the model catches more fraud "
         f"(recall {m['metrics_at_threshold_0_5']['recall']}) but raises many "
         f"more false alerts (precision {m['metrics_at_threshold_0_5']['precision']}). "
         f"In banking operations that trade-off = fraud caught vs. analyst "
         f"review workload and customer friction.")

left, right = st.columns(2)
for col, img, title in [(left, "eda.png", "Exploratory analysis"),
                        (right, "roc_curve.png", "ROC curve")]:
    if (OUT / img).exists():
        col.subheader(title); col.image(str(OUT / img), use_container_width=True)
if (OUT / "confusion_matrix.png").exists():
    st.subheader("Confusion matrix (best threshold)")
    st.image(str(OUT / "confusion_matrix.png"), width=480)

scored_file = OUT / "scored_test_sample.csv"
if scored_file.exists():
    st.subheader("Risk review queue (highest risk first)")
    scored = pd.read_csv(scored_file)
    band = st.selectbox("Filter by risk band", ["All", "High", "Medium", "Low"])
    view = scored if band == "All" else scored[scored.risk_band == band]
    cols = [c for c in ["Time", "Amount", "Class", "risk_score", "risk_band"]
            if c in view.columns]
    st.dataframe(view[cols].head(50), use_container_width=True)
    st.caption("Operations view: High = review/block first, Medium = analyst "
               "check, Low = allow. Class is shown only for demo evaluation; "
               "a live system would not know it in advance.")
