"""
01_eda_preprocessing.py
Module 2: Understanding Data, Exploratory Data Analysis (EDA),
Data Cleaning, Feature Engineering, and PCA Dimensionality Reduction
Dataset: Cardiovascular Disease Dataset (70,000 patient records)
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Set consistent visual styling
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
OUTPUTS_DIR = BASE_DIR / "outputs"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_data() -> pd.DataFrame:
    """Load the raw cardiovascular dataset from disk (or fetch from OpenML if absent)."""
    raw_path = DATA_DIR / "cardiovascular_raw.csv"
    if not raw_path.exists():
        from sklearn.datasets import fetch_openml
        dataset = fetch_openml(data_id=45547, as_frame=True, parser="auto")
        df_raw = dataset.frame.copy()
        df_raw.to_csv(raw_path, index=False)
    else:
        df_raw = pd.read_csv(raw_path)
    return df_raw


def compute_descriptive_stats(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics (Module 2)."""
    stats_rows = []
    for col in numeric_cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        stats_rows.append({
            "Feature": col,
            "Count": int(series.count()),
            "Mean": round(float(series.mean()), 3),
            "Median": round(float(series.median()), 3),
            "Std_Dev": round(float(series.std()), 3),
            "IQR": round(float(q3 - q1), 3),
            "Min": round(float(series.min()), 3),
            "Max": round(float(series.max()), 3),
            "Skewness": round(float(skew(series)), 3),
            "Kurtosis": round(float(kurtosis(series)), 3),
        })
    return pd.DataFrame(stats_rows)


def clean_dataset(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Detect and remove duplicate and physiologically impossible/noisy readings:
    - Exact duplicates
    - Systolic BP (ap_hi) < 60 or > 250 mmHg
    - Diastolic BP (ap_lo) < 30 or > 200 mmHg
    - Inverted blood pressure (ap_lo >= ap_hi)
    - Implausible height (< 120 cm or > 220 cm)
    - Implausible weight (< 30 kg or > 200 kg)
    - Extreme BMI (< 12 or > 60)
    """
    cleaning_log = {
        "raw_rows": int(len(df_raw)),
        "raw_columns": int(df_raw.shape[1]),
        "missing_values_raw": int(df_raw.isnull().sum().sum()),
    }

    df = df_raw.copy()

    # Step 1: Drop exact duplicates
    dup_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    cleaning_log["duplicates_removed"] = dup_count

    # Step 2: Flag noisy blood pressure records
    invalid_ap_hi = (df["ap_hi"] < 60) | (df["ap_hi"] > 250)
    invalid_ap_lo = (df["ap_lo"] < 30) | (df["ap_lo"] > 200)
    inverted_bp = df["ap_lo"] >= df["ap_hi"]
    invalid_height = (df["height"] < 120) | (df["height"] > 220)
    invalid_weight = (df["weight"] < 30) | (df["weight"] > 200)

    cleaning_log["invalid_ap_hi_count"] = int(invalid_ap_hi.sum())
    cleaning_log["invalid_ap_lo_count"] = int(invalid_ap_lo.sum())
    cleaning_log["inverted_bp_count"] = int(inverted_bp.sum())
    cleaning_log["invalid_height_count"] = int(invalid_height.sum())
    cleaning_log["invalid_weight_count"] = int(invalid_weight.sum())

    noise_mask = (
        invalid_ap_hi
        | invalid_ap_lo
        | inverted_bp
        | invalid_height
        | invalid_weight
    )
    cleaning_log["total_noisy_rows_removed"] = int(noise_mask.sum())
    df = df.loc[~noise_mask].reset_index(drop=True)

    # Step 3: Compute BMI and filter extreme BMI anomalies
    bmi_temp = df["weight"] / ((df["height"] / 100.0) ** 2)
    invalid_bmi = (bmi_temp < 12) | (bmi_temp > 60)
    cleaning_log["invalid_bmi_count"] = int(invalid_bmi.sum())
    df = df.loc[~invalid_bmi].reset_index(drop=True)

    cleaning_log["valid_rows_after_cleaning"] = int(len(df))
    cleaning_log["percent_retained"] = round(len(df) / cleaning_log["raw_rows"] * 100.0, 2)
    return df, cleaning_log


def engineer_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Create clinically meaningful domain features (Module 2 Feature Engineering)."""
    df = df_clean.copy()

    # Convert age from days to years
    df["age_years"] = (df["age"] / 365.25).round(2)

    # Body Mass Index (kg / m^2)
    df["bmi"] = (df["weight"] / ((df["height"] / 100.0) ** 2)).round(2)

    # Hemodynamic features
    df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
    df["mean_arterial_pressure"] = (df["ap_lo"] + df["pulse_pressure"] / 3.0).round(2)

    # Binary clinical indicators
    df["gender_male"] = (df["gender"] == 2).astype(int)
    df["is_hypertensive"] = ((df["ap_hi"] >= 140) | (df["ap_lo"] >= 90)).astype(int)

    # Composite metabolic & lifestyle risk indices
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

    # Drop raw age in days & raw gender code (1/2) in favor of clean engineered versions
    df = df.drop(columns=["age", "gender"])
    return df


def generate_eda_plots(df_raw: pd.DataFrame, df_feat: pd.DataFrame) -> dict:
    """Generate and save all Module 2 EDA & PCA visualizations."""
    # 1. Target and Categorical Distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    target_counts = df_feat["cardio"].value_counts().sort_index()
    sns.barplot(
        x=["No CVD (0)", "CVD Present (1)"],
        y=target_counts.values,
        hue=["No CVD (0)", "CVD Present (1)"],
        legend=False,
        ax=axes[0, 0],
        palette=["#4C72B0", "#DD8452"],
    )
    axes[0, 0].set_title("Target Class Distribution (cardio)")
    axes[0, 0].set_ylabel("Patient Count")
    for idx, val in enumerate(target_counts.values):
        axes[0, 0].text(idx, val + 500, f"{val:,}\n({val/len(df_feat)*100:.1f}%)", ha="center", fontsize=9)
    axes[0, 0].set_ylim(0, max(target_counts.values) * 1.18)

    cat_plots = [
        ("cholesterol", "Cholesterol Level vs CVD", {1: "Normal", 2: "Above Norm", 3: "Well Above"}),
        ("gluc", "Glucose Level vs CVD", {1: "Normal", 2: "Above Norm", 3: "Well Above"}),
        ("smoke", "Smoking Status vs CVD", {0: "Non-Smoker", 1: "Smoker"}),
        ("alco", "Alcohol Intake vs CVD", {0: "No", 1: "Yes"}),
        ("active", "Physical Activity vs CVD", {0: "Inactive", 1: "Active"}),
    ]
    for ax, (col, title, labels) in zip(axes.flat[1:], cat_plots):
        plot_df = df_feat[[col, "cardio"]].copy()
        plot_df[col] = plot_df[col].map(labels)
        sns.countplot(data=plot_df, x=col, hue="cardio", ax=ax, palette=["#4C72B0", "#DD8452"])
        ax.set_title(title)
        ax.set_xlabel("")
        ax.legend(title="CVD", labels=["No (0)", "Yes (1)"])

    plt.suptitle("Univariate & Categorical Feature Breakdown vs Cardiovascular Disease", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_target_and_categorical_distributions.png")
    plt.close()

    # 2. Boxplots Before vs After Cleaning (Demonstrating Noisy Data Removal)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    sns.boxplot(x=df_raw["ap_hi"], ax=axes[0, 0], color="#C44E52")
    axes[0, 0].set_title("Raw Systolic BP (ap_hi) — Severe Outliers/Negatives")
    sns.boxplot(x=df_feat["ap_hi"], ax=axes[0, 1], color="#55A868")
    axes[0, 1].set_title("Cleaned Systolic BP (ap_hi: 60–250 mmHg)")

    sns.boxplot(x=df_raw["ap_lo"], ax=axes[1, 0], color="#C44E52")
    axes[1, 0].set_title("Raw Diastolic BP (ap_lo) — Severe Outliers/Negatives")
    sns.boxplot(x=df_feat["ap_lo"], ax=axes[1, 1], color="#55A868")
    axes[1, 1].set_title("Cleaned Diastolic BP (ap_lo: 30–200 mmHg)")

    plt.suptitle("Data Cleaning Impact: Blood Pressure Noise & Outlier Removal", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_univariate_boxplots_before_after.png")
    plt.close()

    # 3. Univariate Histograms + KDE of Key Continuous & Engineered Features
    cont_cols = ["age_years", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "mean_arterial_pressure"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, col in zip(axes.flat, cont_cols):
        sns.histplot(
            data=df_feat,
            x=col,
            hue="cardio",
            bins=30,
            kde=True,
            stat="density",
            common_norm=False,
            ax=ax,
            palette=["#4C72B0", "#DD8452"],
            alpha=0.45,
        )
        ax.set_title(f"Distribution of {col}")
    plt.suptitle("Univariate Distributions & Class Separation (Continuous Features)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_univariate_histograms_kde.png")
    plt.close()

    # 4. Multivariate Correlation Heatmap
    plt.figure(figsize=(13, 10))
    corr_matrix = df_feat.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        annot_kws={"size": 8},
    )
    plt.title("Multivariate Correlation Matrix (Cleaned & Engineered Features)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_bivariate_correlation_heatmap.png")
    plt.close()

    # 5. Dimensionality Reduction: PCA Analysis (Module 2)
    feature_cols = [c for c in df_feat.columns if c != "cardio"]
    X_scaled = StandardScaler().fit_transform(df_feat[feature_cols])
    pca = PCA(random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_90 = int(np.argmax(cum_var >= 0.90) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].plot(range(1, len(cum_var) + 1), cum_var * 100, marker="o", color="#4C72B0", linewidth=2)
    axes[0].axhline(90, color="#C44E52", linestyle="--", label=f"90% Variance ({n_90} components)")
    axes[0].set_title("PCA Cumulative Explained Variance")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Variance Explained (%)")
    axes[0].legend()

    # Plot a stratified 5,000-point sample for clear 2D scatter visualization
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_pca), size=min(5000, len(X_pca)), replace=False)
    scatter = axes[1].scatter(
        X_pca[sample_idx, 0],
        X_pca[sample_idx, 1],
        c=df_feat["cardio"].iloc[sample_idx],
        cmap="coolwarm",
        alpha=0.45,
        s=14,
    )
    axes[1].set_title("2D PCA Projection (PC1 vs PC2)")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    handles, _ = scatter.legend_elements()
    axes[1].legend(handles, ["No CVD (0)", "CVD Present (1)"], title="Class")

    plt.suptitle("Module 2 Dimensionality Reduction: Principal Component Analysis (PCA)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_pca_dimensionality_reduction.png")
    plt.close()

    return {
        "pc1_var_pct": round(float(pca.explained_variance_ratio_[0] * 100), 2),
        "pc2_var_pct": round(float(pca.explained_variance_ratio_[1] * 100), 2),
        "components_for_90pct_variance": n_90,
        "top_correlations_with_cardio": {
            k: round(float(v), 4)
            for k, v in corr_matrix["cardio"].drop("cardio").sort_values(key=abs, ascending=False).head(8).items()
        },
    }


def main():
    print("Loading raw Cardiovascular Disease dataset...")
    df_raw = load_raw_data()

    raw_numeric = ["age", "height", "weight", "ap_hi", "ap_lo"]
    raw_stats = compute_descriptive_stats(df_raw, raw_numeric)
    raw_stats.to_csv(OUTPUTS_DIR / "descriptive_stats_raw.csv", index=False)

    df_clean, cleaning_log = clean_dataset(df_raw)
    df_feat = engineer_features(df_clean)

    cleaned_path = DATA_DIR / "cardiovascular_cleaned.csv"
    df_feat.to_csv(cleaned_path, index=False)

    clean_numeric = ["age_years", "height", "weight", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "mean_arterial_pressure"]
    clean_stats = compute_descriptive_stats(df_feat, clean_numeric)
    clean_stats.to_csv(OUTPUTS_DIR / "descriptive_stats_cleaned.csv", index=False)

    pca_and_corr = generate_eda_plots(df_raw, df_feat)

    class_counts = df_feat["cardio"].value_counts().sort_index().to_dict()
    summary = {
        "cleaning_log": cleaning_log,
        "final_feature_columns": [c for c in df_feat.columns if c != "cardio"],
        "final_feature_count": int(df_feat.shape[1] - 1),
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "pca_and_correlations": pca_and_corr,
    }
    with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("EDA & Preprocessing Complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
