"""
build_notebook.py
Generates a clean, well-structured Jupyter Notebook (.ipynb) compatible with
classic Jupyter Notebook and JupyterLab, covering Modules 1–5 end-to-end.
"""

from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
NB_PATH = BASE_DIR / "Cardiovascular_Disease_ML_Project.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def build():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(md("""
# Cardiovascular Disease Risk Prediction Using Machine Learning
**Comprehensive End-to-End ML Workflow (Syllabus Modules 1–5)**

- **Domain:** Healthcare / Preventive Cardiology  
- **Dataset:** Cardiovascular Disease Dataset (70,000 raw clinical records; **68,573 valid records** after cleaning — well above the 18,000-record minimum)  
- **Algorithms Implemented (Syllabus Modules 3–5):**
  1. Logistic Regression *(Module 3 – Regression Analysis)*
  2. Weighted K-Nearest Neighbors & Uniform KNN Comparison *(Module 3 – Similarity-Based Learning)*
  3. Decision Tree Classifier *(Module 3 – Decision Tree Learning)*
  4. Gaussian Naïve Bayes *(Module 4 – Naïve Bayes for Continuous Attributes)*
  5. Artificial Neural Network — Multi-Layer Perceptron (`MLPClassifier`) *(Module 4 – ANN)*
  6. K-Means Clustering *(Module 5 – Partitional Clustering for Patient Risk Segmentation)*
"""))

    cells.append(md("""
## 1. Environment Setup & Data Loading (Module 1)
We load the raw dataset from `data/cardiovascular_raw.csv` (automatically fetching from OpenML `data_id=45547` if not already cached locally).
"""))

    cells.append(code("""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, silhouette_score,
    classification_report
)

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 120

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
raw_path = DATA_DIR / "cardiovascular_raw.csv"

if not raw_path.exists():
    from sklearn.datasets import fetch_openml
    dataset = fetch_openml(data_id=45547, as_frame=True, parser="auto")
    df_raw = dataset.frame.copy()
    df_raw.to_csv(raw_path, index=False)
else:
    df_raw = pd.read_csv(raw_path)

print(f"Raw dataset shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
df_raw.head()
"""))

    cells.append(md("""
## 2. Understanding Data, Cleaning & Feature Engineering (Module 2)
### 2.1 Raw Data Inspection & Descriptive Statistics
Notice the physiological anomalies in the raw dataset: negative blood pressure readings (`ap_hi = -150`, `ap_lo = -70`), extreme measurement typos (`ap_hi = 16020`, `ap_lo = 11000`), inverted blood pressure (`ap_lo >= ap_hi`), and implausible height/weight extremes (`height = 55 cm`, `weight = 10 kg`).
"""))

    cells.append(code("""
print("Missing values per column:\\n", df_raw.isnull().sum())
print("\\nExact duplicate rows:", df_raw.duplicated().sum())
df_raw[["age", "height", "weight", "ap_hi", "ap_lo"]].describe().T
"""))

    cells.append(md("""
### 2.2 Data Cleaning & Noise Removal
We remove exact duplicates and filter out physiologically impossible readings while retaining **> 97.9%** of the dataset (**68,573 valid records**).
"""))

    cells.append(code("""
df = df_raw.drop_duplicates().reset_index(drop=True)

noise_mask = (
    (df["ap_hi"] < 60) | (df["ap_hi"] > 250)
    | (df["ap_lo"] < 30) | (df["ap_lo"] > 200)
    | (df["ap_lo"] >= df["ap_hi"])
    | (df["height"] < 120) | (df["height"] > 220)
    | (df["weight"] < 30) | (df["weight"] > 200)
)
df = df.loc[~noise_mask].reset_index(drop=True)

# Feature Engineering (Domain-Driven Clinical Features)
df["age_years"] = (df["age"] / 365.25).round(2)
df["bmi"] = (df["weight"] / ((df["height"] / 100.0) ** 2)).round(2)
df = df.loc[(df["bmi"] >= 12) & (df["bmi"] <= 60)].reset_index(drop=True)

df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
df["mean_arterial_pressure"] = (df["ap_lo"] + df["pulse_pressure"] / 3.0).round(2)
df["gender_male"] = (df["gender"] == 2).astype(int)
df["is_hypertensive"] = ((df["ap_hi"] >= 140) | (df["ap_lo"] >= 90)).astype(int)
df["metabolic_risk_score"] = (
    (df["cholesterol"] > 1).astype(int)
    + (df["gluc"] > 1).astype(int)
    + (df["bmi"] >= 30).astype(int)
)
df["lifestyle_risk_score"] = (
    df["smoke"].astype(int)
    + df["alco"].astype(int)
    + (1 - df["active"].astype(int))
)
df = df.drop(columns=["age", "gender"])

print(f"Valid cleaned dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("Class balance:\\n", df["cardio"].value_counts(normalize=True).round(4))
df.head()
"""))

    cells.append(md("""
### 2.3 Univariate, Bivariate, Multivariate Analysis & PCA
"""))

    cells.append(code("""
# Boxplots Before vs After Cleaning
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=df_raw["ap_hi"], ax=axes[0], color="#C44E52")
axes[0].set_title("Raw Systolic BP (ap_hi) — Noisy Outliers")
sns.boxplot(x=df["ap_hi"], ax=axes[1], color="#55A868")
axes[1].set_title("Cleaned Systolic BP (ap_hi: 60–250 mmHg)")
plt.tight_layout()
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12, 9))
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 8})
plt.title("Multivariate Correlation Matrix (Cleaned & Engineered Features)")
plt.tight_layout()
plt.show()
"""))

    cells.append(code("""
# PCA Dimensionality Reduction (Module 2)
feature_cols = [c for c in df.columns if c != "cardio"]
X_scaled_all = StandardScaler().fit_transform(df[feature_cols])
pca = PCA(random_state=42)
X_pca = pca.fit_transform(X_scaled_all)
cum_var = np.cumsum(pca.explained_variance_ratio_)
n_90 = int(np.argmax(cum_var >= 0.90) + 1)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(range(1, len(cum_var) + 1), cum_var * 100, marker="o")
axes[0].axhline(90, color="red", linestyle="--", label=f"90% Variance ({n_90} components)")
axes[0].set_title("PCA Cumulative Explained Variance")
axes[0].set_xlabel("Principal Components")
axes[0].set_ylabel("Variance Explained (%)")
axes[0].legend()

rng = np.random.default_rng(42)
idx = rng.choice(len(X_pca), size=5000, replace=False)
sc = axes[1].scatter(X_pca[idx, 0], X_pca[idx, 1], c=df["cardio"].iloc[idx], cmap="coolwarm", alpha=0.4, s=12)
axes[1].set_title("2D PCA Projection (5,000 Sampled Patients)")
axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.tight_layout()
plt.show()
"""))

    cells.append(md("""
## 3. Train/Test Split, Feature Selection & Hyperparameter Tuning (Modules 2 & 3)
We perform an **80/20 Stratified Train/Test Split** (`54,858` training records and `13,715` test records) and compute **Mutual Information** and **Decision Tree Gini Importance** strictly on the training fold to prevent data leakage.
"""))

    cells.append(code("""
X = df.drop(columns=["cardio"])
y = df["cardio"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
print(f"Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")

mi = mutual_info_classif(X_train, y_train, random_state=42)
dt_probe = DecisionTreeClassifier(max_depth=8, random_state=42).fit(X_train, y_train)
feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Mutual_Info": mi,
    "Tree_Importance": dt_probe.feature_importances_
}).sort_values("Mutual_Info", ascending=False)
feat_imp
"""))

    cells.append(code("""
# Hyperparameter Tuning: Uniform vs Weighted KNN & Decision Tree Depth
X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
    X_train, y_train, test_size=0.20, stratify=y_train, random_state=42
)

knn_results = []
for k in [5, 11, 21, 35, 51]:
    for w in ["uniform", "distance"]:
        pipe_k = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=k, weights=w, n_jobs=-1)),
        ])
        pipe_k.fit(X_tr_sub, y_tr_sub)
        acc = accuracy_score(y_val_sub, pipe_k.predict(X_val_sub))
        auc = roc_auc_score(y_val_sub, pipe_k.predict_proba(X_val_sub)[:, 1])
        knn_results.append({"k": k, "weights": w, "Val_Accuracy": round(acc, 4), "Val_ROC_AUC": round(auc, 4)})

knn_df = pd.DataFrame(knn_results)
best_k = int(knn_df[knn_df["weights"] == "distance"].sort_values("Val_ROC_AUC", ascending=False).iloc[0]["k"])
print("Best Weighted KNN k =", best_k)

dt_results = []
for crit in ["gini", "entropy"]:
    for d in [4, 6, 8, 10, 12]:
        dt_m = DecisionTreeClassifier(criterion=crit, max_depth=d, min_samples_leaf=50, random_state=42).fit(X_tr_sub, y_tr_sub)
        dt_results.append({
            "criterion": crit,
            "max_depth": d,
            "Val_ROC_AUC": round(roc_auc_score(y_val_sub, dt_m.predict_proba(X_val_sub)[:, 1]), 4)
        })
dt_df = pd.DataFrame(dt_results).sort_values("Val_ROC_AUC", ascending=False)
best_crit = dt_df.iloc[0]["criterion"]
best_depth = int(dt_df.iloc[0]["max_depth"])
print(f"Best Decision Tree: criterion={best_crit}, max_depth={best_depth}")

plt.figure(figsize=(8, 4.5))
sns.lineplot(data=knn_df, x="k", y="Val_Accuracy", hue="weights", marker="o")
plt.title("Uniform vs Weighted KNN Accuracy Across k")
plt.xticks([5, 11, 21, 35, 51])
plt.tight_layout()
plt.show()
"""))

    cells.append(md("""
## 4. Training & Evaluating All 5 Supervised Syllabus Algorithms (Modules 3 & 4)
Each algorithm is wrapped in a leak-free `scikit-learn` `Pipeline` and evaluated via **5-Fold Stratified Cross-Validation** plus held-out **Test Set** metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices).
"""))

    cells.append(code("""
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ]),
    f"Weighted KNN (k={best_k})": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=best_k, weights="distance", n_jobs=-1)),
    ]),
    f"Decision Tree ({best_crit}, d={best_depth})": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", DecisionTreeClassifier(criterion=best_crit, max_depth=best_depth, min_samples_leaf=50, random_state=42)),
    ]),
    "Gaussian Naive Bayes": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", GaussianNB()),
    ]),
    "ANN (MLP 64-32)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
            early_stopping=True, validation_fraction=0.1, max_iter=60, random_state=42
        )),
    ]),
}

rows = []
trained = {}
for name, pipe in models.items():
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    trained[name] = {"pipe": pipe, "y_pred": y_pred, "y_prob": y_prob, "cm": confusion_matrix(y_test, y_pred)}
    rows.append({
        "Model": name,
        "Train_Acc": round(accuracy_score(y_train, pipe.predict(X_train)), 4),
        "Test_Acc": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1_Score": round(f1_score(y_test, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "CV_Mean_Acc": round(cv_acc.mean(), 4),
        "Fit_Time_s": round(fit_time, 2),
    })

metrics_df = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)

import joblib
Path("outputs").mkdir(exist_ok=True)
_best_name = str(metrics_df.iloc[0]["Model"])
joblib.dump({"model_name": _best_name, "pipeline": trained[_best_name]["pipe"]}, "outputs/best_model.pkl")

metrics_df
"""))

    cells.append(code("""
# Confusion Matrices & Combined ROC Curves
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, (name, res) in zip(axes.flat, trained.items()):
    sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"])
    ax.set_title(name)
axes.flat[-1].axis("off")
plt.suptitle("Confusion Matrices (Test Set: 13,715 Patients)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5.5))
for name, res in trained.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc_score(y_test, res['y_prob']):.4f})")
plt.plot([0, 1], [0, 1], "k--")
plt.title("ROC Curves Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
"""))

    cells.append(md("""
## 5. Unsupervised Patient Risk Segmentation: K-Means Clustering (Module 5)
We apply **Partitional Clustering (K-Means)** on standardized clinical risk indicators (`age_years`, `bmi`, `ap_hi`, `ap_lo`, `pulse_pressure`, `cholesterol`, `gluc`) and verify natural cardiovascular risk separation across clusters.
"""))

    cells.append(code("""
cluster_cols = ["age_years", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "cholesterol", "gluc"]
X_clust = StandardScaler().fit_transform(df[cluster_cols])

inertias, silhouettes = [], []
k_range = list(range(2, 7))
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    lbl = km.fit_predict(X_clust)
    inertias.append(km.inertia_)
    silhouettes.append(round(silhouette_score(X_clust, lbl, sample_size=10000, random_state=42), 4))

km3 = KMeans(n_clusters=3, n_init=10, random_state=42)
df["cluster"] = km3.fit_predict(X_clust)
profile = df.groupby("cluster")[["age_years", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc", "cardio"]].mean().round(3)
profile["patients"] = df.groupby("cluster").size()
profile["cvd_rate_pct"] = (profile["cardio"] * 100).round(2)
profile.sort_values("cvd_rate_pct")
"""))

    cells.append(md("""
## 6. Live Viva Demo: Interactive Patient Risk Prediction
Use the top-performing model (`ANN (MLP 64-32)`) to predict cardiovascular risk.
- **Cell 1** defines `predict_patient_risk(...)` and verifies sample predictions.
- **Cell 2** prompts **you** to enter each patient value interactively (with an example value shown in every prompt). Press `Enter` on any prompt to accept the example value, or type your own value.
"""))

    cells.append(code("""
import joblib
from pathlib import Path
import pandas as pd

if "trained" in globals() and "metrics_df" in globals():
    best_model_name = metrics_df.iloc[0]["Model"]
    best_pipe = trained[best_model_name]["pipe"]
elif Path("outputs/best_model.pkl").exists():
    bundle = joblib.load("outputs/best_model.pkl")
    best_model_name = bundle["model_name"]
    best_pipe = bundle["pipeline"]
else:
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier

    df_tmp = pd.read_csv("data/cardiovascular_cleaned.csv")
    X_tmp = df_tmp.drop(columns=["cardio"])
    y_tmp = df_tmp["cardio"].astype(int)
    X_tr_tmp, _, y_tr_tmp, _ = train_test_split(X_tmp, y_tmp, test_size=0.20, stratify=y_tmp, random_state=42)
    best_model_name = "ANN (MLP 64-32)"
    best_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
            early_stopping=True, validation_fraction=0.1, max_iter=60, random_state=42
        )),
    ]).fit(X_tr_tmp, y_tr_tmp)

def predict_patient_risk(age_years, height_cm, weight_kg, ap_hi, ap_lo, cholesterol=1, gluc=1, smoke=0, alco=0, active=1, gender_male=1):
    bmi = weight_kg / ((height_cm / 100.0) ** 2)
    pp = ap_hi - ap_lo
    map_bp = ap_lo + pp / 3.0
    sample = pd.DataFrame([{
        "height": height_cm, "weight": weight_kg, "ap_hi": ap_hi, "ap_lo": ap_lo,
        "cholesterol": cholesterol, "gluc": gluc, "smoke": smoke, "alco": alco, "active": active,
        "age_years": age_years, "bmi": round(bmi, 2), "pulse_pressure": pp,
        "mean_arterial_pressure": round(map_bp, 2), "gender_male": gender_male,
        "is_hypertensive": int(ap_hi >= 140 or ap_lo >= 90),
        "metabolic_risk_score": int(cholesterol > 1) + int(gluc > 1) + int(bmi >= 30),
        "lifestyle_risk_score": int(smoke) + int(alco) + int(1 - active),
    }])
    prob = best_pipe.predict_proba(sample)[0, 1]
    label = "HIGH RISK (CVD Positive)" if prob >= 0.50 else "LOW RISK (CVD Negative)"
    return {
        "Model": best_model_name,
        "BMI": round(float(bmi), 2),
        "Pulse_Pressure": round(float(pp), 1),
        "CVD_Probability": round(float(prob), 4),
        "Prediction": label,
    }

print("Model ready:", best_model_name)
"""))

    cells.append(code("""
def get_numeric_input(prompt_text, default_val, cast_fn=float, min_val=None, max_val=None):
    while True:
        raw = input(f"{prompt_text} [Example: {default_val}]: ").strip()
        if raw == "":
            return cast_fn(default_val)
        try:
            val = cast_fn(raw)
        except ValueError:
            print(f"  Invalid entry '{raw}'. Please enter a valid number (e.g., {default_val}).")
            continue
        if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
            print(f"  Value out of valid clinical range [{min_val} - {max_val}]. Try again (e.g., {default_val}).")
            continue
        return val

print("=== Interactive Cardiovascular Risk Predictor ===")
print("Enter patient details below (example values are shown in brackets; press Enter to use the example):\\n")

try:
    age_in = get_numeric_input("1. Age in years (29 - 75)", 52, float, 18, 100)
    gender_in = get_numeric_input("2. Gender (1 = Male, 0 = Female)", 1, int, 0, 1)
    height_in = get_numeric_input("3. Height in cm (120 - 220)", 170, float, 120, 220)
    weight_in = get_numeric_input("4. Weight in kg (30 - 200)", 78, float, 30, 200)
    ap_hi_in = get_numeric_input("5. Systolic BP ap_hi in mmHg (60 - 250)", 135, float, 60, 250)
    while True:
        ap_lo_in = get_numeric_input("6. Diastolic BP ap_lo in mmHg (30 - 200, must be < Systolic BP)", 85, float, 30, 200)
        if ap_lo_in < ap_hi_in:
            break
        print(f"  Diastolic BP ({ap_lo_in}) must be less than Systolic BP ({ap_hi_in}). Please re-enter.")
    chol_in = get_numeric_input("7. Cholesterol (1 = Normal, 2 = Above Normal, 3 = Well Above Normal)", 2, int, 1, 3)
    gluc_in = get_numeric_input("8. Glucose (1 = Normal, 2 = Above Normal, 3 = Well Above Normal)", 1, int, 1, 3)
    smoke_in = get_numeric_input("9. Smoker? (1 = Yes, 0 = No)", 0, int, 0, 1)
    alco_in = get_numeric_input("10. Alcohol intake? (1 = Yes, 0 = No)", 0, int, 0, 1)
    active_in = get_numeric_input("11. Physically active? (1 = Yes, 0 = No)", 1, int, 0, 1)

    result = predict_patient_risk(
        age_years=age_in,
        height_cm=height_in,
        weight_kg=weight_in,
        ap_hi=ap_hi_in,
        ap_lo=ap_lo_in,
        cholesterol=chol_in,
        gluc=gluc_in,
        smoke=smoke_in,
        alco=alco_in,
        active=active_in,
        gender_male=gender_in,
    )

    print("\\n--- Prediction Result ---")
    print(f"Model Used        : {result['Model']}")
    print(f"Calculated BMI    : {result['BMI']} kg/m^2")
    print(f"Pulse Pressure    : {result['Pulse_Pressure']} mmHg")
    print(f"CVD Risk Prob.    : {result['CVD_Probability'] * 100:.2f}%")
    print(f"Final Prediction  : {result['Prediction']}")
except EOFError:
    print("Interactive input skipped in non-interactive execution mode. Run this cell in JupyterLab to enter values.")
"""))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13.9",
        },
    }
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written to: {NB_PATH}")


if __name__ == "__main__":
    build()
