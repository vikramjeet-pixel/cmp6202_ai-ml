"""
CMP6202 D2 Individual Coursework - Vikramjeet Singh (24157603)
Bank Personal Loan Modelling: predict whether a Thera Bank liability
customer will accept a personal loan.

Dataset: Bank_Personal_Loan_Modelling.xlsx (Kaggle, Bank Loan Modelling
by itsmesunil). 5,000 rows x 14 columns. Target: Personal Loan (0/1).

Run:  python3 analysis.py
Needs: pandas, numpy, matplotlib, seaborn, scikit-learn, openpyxl.
Outputs: figures/fig01..fig12.png and results.json in this folder.
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
sns.set_style("whitegrid")
DATA = "Bank_Personal_Loan_Modelling.xlsx"  # same folder as this script
OUT = "."  # figures/ and results.json are written next to this script
RANDOM_STATE = 42

# ---------------------------------------------------------------- load / clean
df = pd.read_excel(DATA, sheet_name="Data")
print("Shape:", df.shape)
print("Missing per column:\n", df.isna().sum().to_string())
print("Duplicate rows:", int(df.duplicated().sum()))

# Data quality: Experience cannot be negative. 52 rows have Experience < 0
# (minimum -3). These are treated as entry errors and clipped to 0, which is
# the smallest plausible value (no professional experience). Rows are kept,
# because 52 of 5,000 is small and the rest of each row is usable.
neg_exp = int((df["Experience"] < 0).sum())
print("Negative Experience values:", neg_exp, "min:", int(df["Experience"].min()))
df["Experience"] = df["Experience"].clip(lower=0)

# ID carries no information about a customer and ZIP Code has 467 distinct
# values with a correlation of 0.00 with the target, so both are dropped.
# Every other column is kept.
df = df.drop(columns=["ID", "ZIP Code"])
FEATURES = ["Age", "Experience", "Income", "Family", "CCAvg", "Education",
            "Mortgage", "Securities Account", "CD Account", "Online",
            "CreditCard"]
TARGET = "Personal Loan"

results = {
    "shape": [int(df.shape[0]), int(df.shape[1]) + 2],  # rows, cols incl. dropped
    "missing_total": int(df.isna().sum().sum()),
    "duplicates": int(df.duplicated().sum()),
    "negative_experience": neg_exp,
    "target_counts": {str(k): int(v) for k, v in
                      df[TARGET].value_counts().sort_index().items()},
    "target_pct": {str(k): round(float(v), 2) for k, v in
                   (df[TARGET].value_counts(normalize=True) * 100)
                   .sort_index().items()},
}
print("Target:\n", df[TARGET].value_counts().to_string())
print(df.describe().round(2).to_string())

# ---------------------------------------------------------------- EDA numbers
corr = df.corr(numeric_only=True)[TARGET].sort_values(ascending=False)
results["corr_with_target"] = {k: round(float(v), 3) for k, v in corr.items()}
results["loan_rate_by_cd"] = {str(k): round(float(v), 4) for k, v in
                              df.groupby("CD Account")[TARGET].mean().items()}
results["loan_rate_by_education"] = {str(k): round(float(v), 4) for k, v in
                                     df.groupby("Education")[TARGET].mean().items()}
results["loan_rate_by_family"] = {str(k): round(float(v), 4) for k, v in
                                  df.groupby("Family")[TARGET].mean().items()}
results["loan_rate_by_online"] = {str(k): round(float(v), 4) for k, v in
                                  df.groupby("Online")[TARGET].mean().items()}
results["loan_rate_by_creditcard"] = {str(k): round(float(v), 4) for k, v in
                                      df.groupby("CreditCard")[TARGET].mean().items()}
results["loan_rate_by_securities"] = {str(k): round(float(v), 4) for k, v in
                                      df.groupby("Securities Account")[TARGET].mean().items()}
results["income_quartiles"] = {}
for lab, grp in df.groupby(pd.qcut(df["Income"], 4)):
    results["income_quartiles"][str(lab)] = {
        "n": int(len(grp)), "loan_rate": round(float(grp[TARGET].mean()), 4)}
results["ccavg_quartiles"] = {}
for lab, grp in df.groupby(pd.qcut(df["CCAvg"], 4, duplicates="drop")):
    results["ccavg_quartiles"][str(lab)] = {
        "n": int(len(grp)), "loan_rate": round(float(grp[TARGET].mean()), 4)}
results["mean_income_by_loan"] = {str(k): round(float(v), 1) for k, v in
                                  df.groupby(TARGET)["Income"].mean().items()}
results["mean_ccavg_by_loan"] = {str(k): round(float(v), 2) for k, v in
                                 df.groupby(TARGET)["CCAvg"].mean().items()}
results["mean_mortgage_by_loan"] = {str(k): round(float(v), 1) for k, v in
                                    df.groupby(TARGET)["Mortgage"].mean().items()}
results["mortgage_gt0"] = int((df["Mortgage"] > 0).sum())
results["age_range"] = [int(df["Age"].min()), int(df["Age"].max())]
results["income_range"] = [int(df["Income"].min()), int(df["Income"].max())]
print(json.dumps(results, indent=2))

# ---------------------------------------------------------------- split
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
print("Train:", X_train.shape, "Test:", X_test.shape,
      "train loan rate:", round(float(y_train.mean()), 4),
      "test loan rate:", round(float(y_test.mean()), 4))
results["train_size"] = int(len(X_train))
results["test_size"] = int(len(X_test))
results["train_loan_rate"] = round(float(y_train.mean()), 4)
results["test_loan_rate"] = round(float(y_test.mean()), 4)

# ---------------------------------------------------------------- figures 1-8 (EDA)
def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/figures/{name}", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)

# Fig 1: target balance
fig, ax = plt.subplots(figsize=(6.5, 4))
counts = df[TARGET].value_counts().sort_index()
ax.bar(["No loan (0)", "Took loan (1)"], counts.values, color=["#4a7bb5", "#c0392b"])
for i, v in enumerate(counts.values):
    ax.text(i, v + 60, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", fontsize=10)
ax.set_ylabel("Number of customers")
ax.set_title("Target class balance: most customers did not take a loan")
ax.set_ylim(0, 5200)
save(fig, "fig01_target_distribution.png")

# Fig 2: histograms
fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, col in zip(axes.flat, ["Age", "Experience", "Income", "CCAvg"]):
    ax.hist(df[col], bins=30, color="#4a7bb5", edgecolor="white")
    ax.set_title(col)
    ax.set_ylabel("Customers")
save(fig, "fig02_feature_histograms.png")

# Fig 3: box plots by loan status
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
sns.boxplot(data=df, x=TARGET, y="Income", ax=axes[0], palette=["#4a7bb5", "#c0392b"])
axes[0].set_title("Income by loan status")
axes[0].set_xlabel("Personal Loan (0 = no, 1 = yes)")
axes[0].set_ylabel("Income ($000 per year)")
sns.boxplot(data=df, x=TARGET, y="CCAvg", ax=axes[1], palette=["#4a7bb5", "#c0392b"])
axes[1].set_title("Average credit card spending by loan status")
axes[1].set_xlabel("Personal Loan (0 = no, 1 = yes)")
axes[1].set_ylabel("CCAvg ($000 per month)")
save(fig, "fig03_boxplots_by_class.png")

# Fig 4: correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f",
            cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation between numeric features and the target")
save(fig, "fig04_correlation_heatmap.png")

# Fig 5: loan rate by CD Account
fig, ax = plt.subplots(figsize=(6.5, 4))
rates = df.groupby("CD Account")[TARGET].mean() * 100
ax.bar(["No CD account", "Has CD account"], rates.values, color=["#4a7bb5", "#c0392b"])
for i, v in enumerate(rates.values):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=11)
ax.set_ylabel("Customers who took a loan (%)")
ax.set_title("Loan take-up is far higher for CD account holders")
ax.set_ylim(0, 55)
save(fig, "fig05_loan_rate_by_cd.png")

# Fig 6: loan rate by Education
fig, ax = plt.subplots(figsize=(6.5, 4))
rates = df.groupby("Education")[TARGET].mean() * 100
ax.bar(["Undergrad (1)", "Graduate (2)", "Advanced (3)"], rates.values,
       color=["#4a7bb5", "#5b9bd5", "#c0392b"])
for i, v in enumerate(rates.values):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=11)
ax.set_ylabel("Customers who took a loan (%)")
ax.set_title("Loan take-up rises with education level")
ax.set_ylim(0, 17)
save(fig, "fig06_loan_rate_by_education.png")

# Fig 7: loan rate by Income quartile
fig, ax = plt.subplots(figsize=(7, 4.2))
labels = ["$8-39k", "$39-64k", "$64-98k", "$98-224k"]
rates = [v["loan_rate"] * 100 for v in results["income_quartiles"].values()]
ax.bar(labels, rates, color=["#4a7bb5", "#5b9bd5", "#7fb3d5", "#c0392b"])
for i, v in enumerate(rates):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=11)
ax.set_ylabel("Customers who took a loan (%)")
ax.set_title("Loan take-up by income quartile: the top quarter dominates")
ax.set_ylim(0, 42)
save(fig, "fig07_loan_rate_by_income_quartile.png")

# Fig 8: loan rate by CCAvg quartile and by Family
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
rates = [v["loan_rate"] * 100 for v in results["ccavg_quartiles"].values()]
axes[0].bar(["$0-0.7k", "$0.7-1.5k", "$1.5-2.5k", "$2.5-10k"], rates,
            color=["#4a7bb5", "#5b9bd5", "#7fb3d5", "#c0392b"])
for i, v in enumerate(rates):
    axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=10)
axes[0].set_ylabel("Customers who took a loan (%)")
axes[0].set_title("Loan take-up by credit card spending")
axes[0].set_ylim(0, 35)
fr = df.groupby("Family")[TARGET].mean() * 100
axes[1].bar(["1", "2", "3", "4"], fr.values, color="#4a7bb5")
for i, v in enumerate(fr.values):
    axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=10)
axes[1].set_xlabel("Family size")
axes[1].set_ylabel("Customers who took a loan (%)")
axes[1].set_title("Loan take-up by family size")
axes[1].set_ylim(0, 16)
save(fig, "fig08_loan_rate_by_ccavg_and_family.png")

# ---------------------------------------------------------------- models
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
models = {
    "Logistic Regression": (
        Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000,
                                             random_state=RANDOM_STATE))]),
        {"clf__C": [0.01, 0.1, 1, 10],
         "clf__class_weight": [None, "balanced"]}),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {"n_estimators": [200], "max_depth": [None, 10, 20],
         "min_samples_leaf": [1, 2], "class_weight": [None, "balanced_subsample"]}),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [150], "learning_rate": [0.05, 0.1],
         "max_depth": [2, 3]}),
}
test_results = {}
preds = {}
probas = {}
for name, (est, grid) in models.items():
    search = GridSearchCV(est, grid, cv=cv, scoring="f1",
                          n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)[:, 1]
    preds[name] = y_pred
    probas[name] = y_proba
    test_results[name] = {
        "best_params": {k: str(v) for k, v in search.best_params_.items()},
        "cv_f1": round(float(search.best_score_), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, digits=3),
    }
    print(name, test_results[name])
    if name == "Random Forest":
        results["rf_importance"] = {
            f: round(float(v), 4)
            for f, v in sorted(zip(FEATURES, best.feature_importances_),
                               key=lambda t: -t[1])}
    if name == "Logistic Regression":
        coefs = best.named_steps["clf"].coef_[0]
        results["lr_coefficients"] = {
            f: round(float(v), 3)
            for f, v in sorted(zip(FEATURES, coefs), key=lambda t: -abs(t[1]))}

results["test_results"] = test_results

# Fig 9: confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, name in zip(axes, models):
    cm = confusion_matrix(y_test, preds[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
save(fig, "fig09_confusion_matrices_test.png")

# Fig 10: ROC curves
fig, ax = plt.subplots(figsize=(7, 5.5))
for name in models:
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    ax.plot(fpr, tpr, label=f"{name} (AUC = {test_results[name]['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Chance (AUC = 0.500)")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves on the test set")
ax.legend(loc="lower right")
save(fig, "fig10_roc_curves.png")

# Fig 11: model comparison
fig, ax = plt.subplots(figsize=(8, 5))
metrics = ["accuracy", "precision", "recall", "f1"]
x = np.arange(len(metrics))
width = 0.25
for i, name in enumerate(models):
    vals = [test_results[name][m] for m in metrics]
    ax.bar(x + (i - 1) * width, vals, width, label=name)
    for j, v in enumerate(vals):
        ax.text(x[j] + (i - 1) * width, v + 0.015, f"{v:.2f}",
                ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score"])
ax.set_ylabel("Score")
ax.set_title("Test set performance of the three models")
ax.set_ylim(0, 1.12)
ax.legend()
save(fig, "fig11_model_comparison.png")

# Fig 12: Random Forest feature importance
fig, ax = plt.subplots(figsize=(7.5, 5))
imp = results["rf_importance"]
ax.barh(list(reversed(list(imp.keys()))), list(reversed(list(imp.values()))),
        color="#4a7bb5")
ax.set_xlabel("Importance")
ax.set_title("Random Forest feature importance")
save(fig, "fig12_feature_importance.png")

with open(f"{OUT}/results.json", "w") as f:
    json.dump(results, f, indent=2)
print("DONE. Results saved to results.json")
