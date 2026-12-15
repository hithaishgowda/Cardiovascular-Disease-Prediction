"""
02_modeling_evaluation.py
Modules 3, 4, and 5: Supervised Learning (Logistic Regression, Weighted KNN,
Decision Tree, Gaussian Naive Bayes, ANN/MLP) + Unsupervised Clustering (K-Means)
Evaluates, tunes, cross-validates, and visualizes all models.
"""

from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    silhouette_score,
)

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_binary_model(name: str, pipe: Pipeline, X_train, y_train, X_test, y_test, cv) -> dict:
    """Fit pipeline, compute train/test/CV metrics, and return predictions & scores."""
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_train_pred = pipe.predict(X_train)
    y_test_pred = pipe.predict(X_test)
    y_test_prob = pipe.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    metrics = {
        "Model": name,
        "Train_Accuracy": round(float(accuracy_score(y_train, y_train_pred)), 4),
        "Test_Accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_test_pred)), 4),
        "Recall": round(float(recall_score(y_test, y_test_pred)), 4),
        "F1_Score": round(float(f1_score(y_test, y_test_pred)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, y_test_prob)), 4),
        "CV_Mean_Accuracy": round(float(cv_scores.mean()), 4),
        "CV_Std_Accuracy": round(float(cv_scores.std()), 4),
        "Fit_Time_Sec": round(float(train_time), 2),
    }
    return {
        "metrics": metrics,
        "y_test_pred": y_test_pred,
        "y_test_prob": y_test_prob,
        "cm": confusion_matrix(y_test, y_test_pred),
        "pipeline": pipe,
    }


def main():
    df = pd.read_csv(DATA_DIR / "cardiovascular_cleaned.csv")
    X = df.drop(columns=["cardio"])
    y = df["cardio"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"Total valid records: {len(df):,} | Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ------------------------------------------------------------------
    # 1. Feature Selection Analysis (Mutual Information & Decision Tree)
    # ------------------------------------------------------------------
    mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
    dt_probe = DecisionTreeClassifier(max_depth=8, random_state=42).fit(X_train, y_train)
    feat_imp_df = pd.DataFrame({
        "Feature": X.columns,
        "Mutual_Info": mi_scores,
        "Tree_Importance": dt_probe.feature_importances_,
    }).sort_values("Mutual_Info", ascending=False)
    feat_imp_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(data=feat_imp_df, y="Feature", x="Mutual_Info", ax=axes[0], color="#4C72B0")
    axes[0].set_title("Mutual Information Score (Filter Selection)")
    dt_sorted = feat_imp_df.sort_values("Tree_Importance", ascending=False)
    sns.barplot(data=dt_sorted, y="Feature", x="Tree_Importance", ax=axes[1], color="#55A868")
    axes[1].set_title("Decision Tree Gini Importance (Embedded Selection)")
    plt.suptitle("Module 2 Feature Selection: Predictive Power of Clinical & Engineered Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_feature_importance_mutual_info.png")
    plt.close()

    # ------------------------------------------------------------------
    # 2. Hyperparameter Tuning: Uniform vs Weighted KNN (Module 3)
    # ------------------------------------------------------------------
    X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train, random_state=42
    )
    knn_rows = []
    for k in [5, 11, 21, 35, 51]:
        for weight_mode in ["uniform", "distance"]:
            pipe_knn = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=k, weights=weight_mode, n_jobs=-1)),
            ])
            pipe_knn.fit(X_tr_sub, y_tr_sub)
            val_pred = pipe_knn.predict(X_val_sub)
            val_prob = pipe_knn.predict_proba(X_val_sub)[:, 1]
            knn_rows.append({
                "k": k,
                "weights": weight_mode,
                "Val_Accuracy": round(float(accuracy_score(y_val_sub, val_pred)), 4),
                "Val_ROC_AUC": round(float(roc_auc_score(y_val_sub, val_prob)), 4),
            })
    knn_tuning_df = pd.DataFrame(knn_rows)
    knn_tuning_df.to_csv(OUTPUTS_DIR / "knn_tuning.csv", index=False)

    best_knn_row = knn_tuning_df[knn_tuning_df["weights"] == "distance"].sort_values("Val_ROC_AUC", ascending=False).iloc[0]
    best_k = int(best_knn_row["k"])

    plt.figure(figsize=(8.5, 5))
    sns.lineplot(data=knn_tuning_df, x="k", y="Val_Accuracy", hue="weights", marker="o", linewidth=2.2)
    plt.title("Module 3 Similarity Learning: Uniform vs Weighted KNN across k")
    plt.ylabel("Validation Accuracy")
    plt.xlabel("Number of Neighbors (k)")
    plt.xticks([5, 11, 21, 35, 51])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "07_knn_k_tuning_and_weighted_vs_uniform.png")
    plt.close()

    # ------------------------------------------------------------------
    # 3. Hyperparameter Tuning: Decision Tree Depth & Criterion (Module 3)
    # ------------------------------------------------------------------
    dt_rows = []
    for crit in ["gini", "entropy"]:
        for depth in [4, 6, 8, 10, 12]:
            clf_dt = DecisionTreeClassifier(
                criterion=crit, max_depth=depth, min_samples_leaf=50, random_state=42
            )
            clf_dt.fit(X_tr_sub, y_tr_sub)
            dt_rows.append({
                "criterion": crit,
                "max_depth": depth,
                "Train_Accuracy": round(float(accuracy_score(y_tr_sub, clf_dt.predict(X_tr_sub))), 4),
                "Val_Accuracy": round(float(accuracy_score(y_val_sub, clf_dt.predict(X_val_sub))), 4),
                "Val_ROC_AUC": round(float(roc_auc_score(y_val_sub, clf_dt.predict_proba(X_val_sub)[:, 1])), 4),
            })
    dt_tuning_df = pd.DataFrame(dt_rows)
    dt_tuning_df.to_csv(OUTPUTS_DIR / "dt_tuning.csv", index=False)
    best_dt_row = dt_tuning_df.sort_values("Val_ROC_AUC", ascending=False).iloc[0]
    best_dt_crit = str(best_dt_row["criterion"])
    best_dt_depth = int(best_dt_row["max_depth"])

    # ------------------------------------------------------------------
    # 4. Build & Evaluate All 5 Syllabus Supervised Models (Modules 3 & 4)
    # ------------------------------------------------------------------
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
        f"Decision Tree ({best_dt_crit}, d={best_dt_depth})": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(
                criterion=best_dt_crit, max_depth=best_dt_depth, min_samples_leaf=50, random_state=42
            )),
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
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-3,
                learning_rate_init=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                max_iter=60,
                random_state=42,
            )),
        ]),
    }

    results = {}
    metrics_list = []
    for name, pipe in models.items():
        print(f"Training and evaluating: {name}...")
        res = evaluate_binary_model(name, pipe, X_train, y_train, X_test, y_test, cv)
        results[name] = res
        metrics_list.append(res["metrics"])

    metrics_df = pd.DataFrame(metrics_list).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(OUTPUTS_DIR / "metrics_summary.csv", index=False)

    best_model_name = str(metrics_df.iloc[0]["Model"])
    joblib.dump(
        {"model_name": best_model_name, "pipeline": results[best_model_name]["pipeline"]},
        OUTPUTS_DIR / "best_model.pkl",
    )

    # Visualize top 3 levels of the trained Decision Tree
    dt_key = [k for k in results if k.startswith("Decision Tree")][0]
    dt_clf = results[dt_key]["pipeline"].named_steps["clf"]
    plt.figure(figsize=(20, 9))
    plot_tree(
        dt_clf,
        feature_names=list(X.columns),
        class_names=["No CVD", "CVD"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=9,
    )
    plt.title(f"Decision Tree Rules (Top 3 Levels of {dt_key})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "08_decision_tree_visualization.png")
    plt.close()

    # Confusion Matrices Grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (name, res) in zip(axes.flat, results.items()):
        sns.heatmap(
            res["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
        )
        ax.set_title(f"{name}\nAcc={res['metrics']['Test_Accuracy']:.3f} | F1={res['metrics']['F1_Score']:.3f}")
    axes.flat[-1].axis("off")
    plt.suptitle("Confusion Matrices Across All 5 Syllabus ML Algorithms (Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "09_confusion_matrices.png")
    plt.close()

    # Combined ROC Curves
    plt.figure(figsize=(8.5, 6.5))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_test_prob"])
        auc_val = res["metrics"]["ROC_AUC"]
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance (AUC = 0.5000)")
    plt.title("ROC Curve Comparison Across Supervised ML Algorithms", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall / Sensitivity)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "10_roc_curves_comparison.png")
    plt.close()

    # Grouped Bar Chart Comparison
    plot_melt = metrics_df.melt(
        id_vars="Model",
        value_vars=["Test_Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(13, 6))
    ax = sns.barplot(data=plot_melt, x="Model", y="Score", hue="Metric")
    plt.ylim(0.50, 0.86)
    plt.title("Model Performance Comparison (Test Set Metrics)", fontsize=13, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    plt.legend(loc="upper right", ncol=5)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "11_model_comparison_metrics.png")
    plt.close()

    # ------------------------------------------------------------------
    # 5. Module 5 Unsupervised Learning: K-Means Patient Risk Clustering
    # ------------------------------------------------------------------
    cluster_cols = ["age_years", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "cholesterol", "gluc"]
    X_clust = StandardScaler().fit_transform(df[cluster_cols])

    inertias = []
    silhouettes = []
    k_range = list(range(2, 7))
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_clust)
        inertias.append(float(km.inertia_))
        sil = float(silhouette_score(X_clust, labels, sample_size=10000, random_state=42))
        silhouettes.append(round(sil, 4))

    km_final = KMeans(n_clusters=3, n_init=10, random_state=42)
    df["risk_cluster"] = km_final.fit_predict(X_clust)
    cluster_profile = (
        df.groupby("risk_cluster")[["age_years", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc", "cardio"]]
        .mean()
        .round(3)
    )
    cluster_profile["patient_count"] = df.groupby("risk_cluster").size()
    cluster_profile["cvd_rate_pct"] = (cluster_profile["cardio"] * 100).round(2)
    cluster_profile = cluster_profile.sort_values("cvd_rate_pct").reset_index()
    cluster_profile.to_csv(OUTPUTS_DIR / "kmeans_cluster_profiles.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(k_range, inertias, marker="o", linewidth=2, color="#4C72B0")
    axes[0].set_title("K-Means Elbow Method (Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")

    axes[1].plot(k_range, silhouettes, marker="s", linewidth=2, color="#55A868")
    axes[1].set_title("Silhouette Score vs k (10k Sample)")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")

    cluster_labels_x = [
        f"Cluster {c}\n(n={n:,})"
        for c, n in zip(cluster_profile["risk_cluster"], cluster_profile["patient_count"])
    ]
    sns.barplot(
        data=cluster_profile,
        x=cluster_labels_x,
        y="cvd_rate_pct",
        hue=cluster_labels_x,
        legend=False,
        ax=axes[2],
        palette=["#55A868", "#CCB974", "#C44E52"],
    )
    axes[2].set_title("CVD Prevalence Across K-Means Clusters (k=3)")
    axes[2].set_ylabel("CVD Prevalence (%)")
    for idx, val in enumerate(cluster_profile["cvd_rate_pct"]):
        axes[2].text(idx, val + 1.2, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[2].set_ylim(0, 100)

    plt.suptitle("Module 5 Unsupervised Learning: K-Means Patient Risk Segmentation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "12_kmeans_clustering_analysis.png")
    plt.close()

    summary = {
        "total_valid_records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "best_weighted_knn_k": best_k,
        "best_decision_tree": {"criterion": best_dt_crit, "max_depth": best_dt_depth},
        "supervised_metrics": metrics_df.to_dict(orient="records"),
        "clustering_k_range": k_range,
        "clustering_inertias": inertias,
        "clustering_silhouettes": silhouettes,
        "cluster_profiles": cluster_profile.to_dict(orient="records"),
    }
    with open(OUTPUTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL MODEL COMPARISON ===")
    print(metrics_df.to_string(index=False))
    print("\n=== K-MEANS CLUSTER PROFILES ===")
    print(cluster_profile.to_string(index=False))


if __name__ == "__main__":
    main()
