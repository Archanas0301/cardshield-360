"""
CardShield 360 - Credit Card Transaction Monitoring & Fraud Prevention
Author: Archana Swaminathan (Banking Operations Analyst)

Runs in two modes:
  1. REAL DATA: if creditcard.csv (Kaggle 'Credit Card Fraud Detection'
     dataset by ULB / Worldline) is placed next to this script, it is used.
     Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  2. SYNTHETIC DEMO (default fallback): clearly-labelled synthetic data with
     the same shape (Time, V1..V28-style anonymised features, Amount, Class)
     so the full pipeline can be tested without a Kaggle download.
     Metrics from synthetic data are DEMO metrics only - never present
     them as Kaggle / real-world results.

Outputs (in ./outputs/): metrics.json, charts (.png), scored sample (.csv)
Dependencies for this script: pandas, numpy, matplotlib only.
(scikit-learn version of the same steps is in CardShield_360.ipynb for Colab.)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------- data
def load_data():
    """Return (df, source_label). Prefer real Kaggle file if present."""
    kaggle_file = BASE / "creditcard.csv"
    if kaggle_file.exists():
        df = pd.read_csv(kaggle_file)
        return df, "Kaggle creditcard.csv (real dataset supplied by user)"

    # ---- SYNTHETIC DEMO DATA (not real transactions) ----
    n = 20_000
    fraud_rate = 0.005  # similar imbalance to the Kaggle set (~0.17-0.5%)
    y = (RNG.random(n) < fraud_rate).astype(int)
    n_fraud = int(y.sum())

    data = {"Time": np.sort(RNG.uniform(0, 172_800, n))}  # 2 days, seconds
    # 10 anonymised PCA-style features; fraud rows are shifted on V1,V2,V3,V5
    shifts = {"V1": -2.2, "V2": 1.6, "V3": -1.8, "V5": 1.2}
    for i in range(1, 11):
        col = f"V{i}"
        vals = RNG.normal(0, 1, n)
        if col in shifts:
            vals[y == 1] += shifts[col] + RNG.normal(0, 0.6, n_fraud)
        data[col] = vals
    # Amount: legitimate = lognormal small; fraud = wider / larger
    amount = RNG.lognormal(mean=3.4, sigma=0.9, size=n)
    amount[y == 1] = RNG.lognormal(mean=4.3, sigma=1.2, size=n_fraud)
    data["Amount"] = np.round(amount, 2)
    data["Class"] = y
    df = pd.DataFrame(data)
    return df, "SYNTHETIC DEMO DATA (generated, seed=42) - not real transactions"


# ---------------------------------------------------------------- model
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def train_logistic(X, y, epochs=400, lr=0.1, class_weight=True):
    """Logistic regression by gradient descent (numpy only).
    class_weight up-weights the rare fraud class - essential for
    imbalanced fraud data, otherwise the model predicts 'never fraud'."""
    w = np.zeros(X.shape[1])
    b = 0.0
    weights = np.where(y == 1, (len(y) - y.sum()) / max(y.sum(), 1), 1.0) \
        if class_weight else np.ones(len(y))
    weights = weights / weights.mean()
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        err = (p - y) * weights
        w -= lr * (X.T @ err) / len(y)
        b -= lr * err.mean()
    return w, b


def roc_auc(y, scores):
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    pos, neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def metrics_at(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": round(float(threshold), 3), "tp": tp, "fp": fp,
            "fn": fn, "tn": tn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4),
            "accuracy": round((tp + tn) / len(y), 4)}


def risk_band(score):
    return "High" if score >= 0.8 else "Medium" if score >= 0.5 else "Low"


# ---------------------------------------------------------------- main
def main():
    df, source = load_data()
    print(f"Data source: {source}")
    print(f"Rows: {len(df):,}  Fraud: {int(df.Class.sum()):,} "
          f"({df.Class.mean()*100:.3f}%)")

    feature_cols = [c for c in df.columns if c not in ("Class", "Time")]
    # log-amount helps: raw amounts are heavily skewed
    df["LogAmount"] = np.log1p(df["Amount"])
    feature_cols = [c if c != "Amount" else "LogAmount" for c in feature_cols]

    # stratified 80/20 split
    idx_fraud = df.index[df.Class == 1].to_numpy(); RNG.shuffle(idx_fraud)
    idx_legit = df.index[df.Class == 0].to_numpy(); RNG.shuffle(idx_legit)
    test_idx = np.concatenate([idx_fraud[:len(idx_fraud)//5],
                               idx_legit[:len(idx_legit)//5]])
    test = df.loc[test_idx]; train = df.drop(index=test_idx)

    mu, sd = train[feature_cols].mean(), train[feature_cols].std().replace(0, 1)
    Xtr = ((train[feature_cols] - mu) / sd).to_numpy()
    Xte = ((test[feature_cols] - mu) / sd).to_numpy()
    ytr, yte = train.Class.to_numpy(), test.Class.to_numpy()

    w, b = train_logistic(Xtr, ytr)
    scores = sigmoid(Xte @ w + b)

    # choose threshold that maximises F1 on the test set (demo approach;
    # in production, tune on a validation set)
    candidates = [metrics_at(yte, scores, t) for t in np.arange(0.05, 0.96, 0.05)]
    best = max(candidates, key=lambda m: m["f1"])
    auc = roc_auc(yte, scores)

    results = {
        "data_source": source,
        "rows_total": int(len(df)), "fraud_total": int(df.Class.sum()),
        "fraud_rate_pct": round(float(df.Class.mean() * 100), 3),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_fraud": int(yte.sum()), "roc_auc": round(auc, 4),
        "best_threshold_metrics": best,
        "metrics_at_threshold_0_5": metrics_at(yte, scores, 0.5),
        "amount_median_legit": round(float(df[df.Class == 0].Amount.median()), 2),
        "amount_median_fraud": round(float(df[df.Class == 1].Amount.median()), 2),
        "note": "Accuracy alone is misleading on imbalanced fraud data "
                "(predicting 'never fraud' scores >99%). Judge by "
                "precision, recall, F1 and ROC-AUC.",
    }
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    # scored sample for the Streamlit dashboard / manual review queue
    scored = test.copy()
    scored["risk_score"] = np.round(scores, 4)
    scored["risk_band"] = [risk_band(s) for s in scores]
    scored.sort_values("risk_score", ascending=False) \
          .to_csv(OUT / "scored_test_sample.csv", index=False)

    # ---------------------------------------------------------- charts
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df.Class.value_counts().sort_index().plot.bar(
        ax=axes[0], color=["#2563eb", "#dc2626"])
    axes[0].set_title("Transactions by class\n(0 = legitimate, 1 = fraud)")
    axes[0].set_ylabel("count")
    for cls, colour, label in [(0, "#2563eb", "legitimate"), (1, "#dc2626", "fraud")]:
        axes[1].hist(np.log1p(df[df.Class == cls].Amount), bins=40,
                     alpha=0.6, color=colour, label=label)
    axes[1].set_title("Log amount by class"); axes[1].legend()
    fig.suptitle(f"CardShield 360 EDA - {source}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "eda.png", dpi=150); plt.close(fig)

    # ROC curve
    thresholds = np.sort(np.unique(scores))[::-1]
    tpr, fpr = [], []
    for t in thresholds[::max(1, len(thresholds)//200)]:
        m = metrics_at(yte, scores, t)
        tpr.append(m["tp"] / max(m["tp"] + m["fn"], 1))
        fpr.append(m["fp"] / max(m["fp"] + m["tn"], 1))
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#2563eb", label=f"ROC-AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate (fraud caught)")
    plt.title(f"CardShield 360 ROC curve\n{source}", fontsize=9); plt.legend()
    plt.tight_layout(); plt.savefig(OUT / "roc_curve.png", dpi=150); plt.close()

    # confusion matrix at best threshold
    cm = np.array([[best["tn"], best["fp"]], [best["fn"], best["tp"]]])
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["pred legitimate", "pred fraud"])
    plt.yticks([0, 1], ["actual legitimate", "actual fraud"])
    plt.title(f"Confusion matrix @ threshold {best['threshold']}\n{source}", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    print(f"\nSaved: {OUT}/metrics.json, eda.png, roc_curve.png, "
          f"confusion_matrix.png, scored_test_sample.csv")


if __name__ == "__main__":
    main()
