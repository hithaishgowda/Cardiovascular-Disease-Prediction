"""
03_generate_docx_report.py
Generates a formatted academic Word (.docx) Project Report embedding
all tables, exact observed metrics, and high-resolution plots.
"""

from pathlib import Path
import json
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
DOCX_PATH = BASE_DIR / "Project_Report.docx"


def set_cell_bg(cell, hex_color: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_styled_table(doc: Document, df: pd.DataFrame, col_widths=None):
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for i, col_name in enumerate(df.columns):
        hdr_cells[i].text = str(col_name)
        set_cell_bg(hdr_cells[i], "1F4E79")
        for p in hdr_cells[i].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
                r.font.color.rgb = RGBColor(255, 255, 255)

    for row_idx, (_, row) in enumerate(df.iterrows()):
        row_cells = table.add_row().cells
        bg = "F2F6FA" if row_idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate(row):
            row_cells[i].text = str(val)
            set_cell_bg(row_cells[i], bg)
            for p in row_cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                for r in p.runs:
                    r.font.size = Pt(8.5)

    if col_widths:
        for row in table.rows:
            for idx, w in enumerate(col_widths):
                row.cells[idx].width = Inches(w)
    doc.add_paragraph()


def add_figure(doc: Document, filename: str, caption: str, width_inches: float = 6.3):
    img_path = PLOTS_DIR / filename
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_cap = p_cap.add_run(caption)
    run_cap.italic = True
    run_cap.font.size = Pt(9)
    run_cap.font.color.rgb = RGBColor(80, 80, 80)


def main():
    with open(OUTPUTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda_summary = json.load(f)
    with open(OUTPUTS_DIR / "metrics_summary.json", encoding="utf-8") as f:
        metrics_summary = json.load(f)

    raw_stats = pd.read_csv(OUTPUTS_DIR / "descriptive_stats_raw.csv")
    clean_stats = pd.read_csv(OUTPUTS_DIR / "descriptive_stats_cleaned.csv")
    metrics_df = pd.read_csv(OUTPUTS_DIR / "metrics_summary.csv")
    cluster_df = pd.read_csv(OUTPUTS_DIR / "kmeans_cluster_profiles.csv")

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    # ------------------------------------------------------------------
    # Title Page
    # ------------------------------------------------------------------
    for _ in range(3):
        doc.add_paragraph()

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run("Cardiovascular Disease Risk Prediction\nUsing Machine Learning")
    r_title.bold = True
    r_title.font.size = Pt(26)
    r_title.font.color.rgb = RGBColor(31, 78, 121)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run(
        "Comprehensive Project Report Covering Syllabus Modules 1–5\n"
        "Healthcare Analytics | 68,573 Valid Patient Records | Comparative Supervised & Unsupervised ML"
    )
    r_sub.font.size = Pt(13)
    r_sub.font.color.rgb = RGBColor(70, 70, 70)

    doc.add_paragraph()
    meta_df = pd.DataFrame([
        ("Domain", "Healthcare / Preventive Cardiology"),
        ("Dataset", "Cardiovascular Disease Dataset (OpenML ID: 45547)"),
        ("Dataset Volume", "70,000 Raw Records -> 68,573 Valid Records (Train: 54,858 | Test: 13,715)"),
        ("Tools & Stack", "Python 3.13, Scikit-learn 1.7, Pandas, NumPy, Matplotlib, Seaborn, Jupyter"),
        ("Algorithms Evaluated", "Logistic Regression, Weighted KNN, Decision Tree, Gaussian Naive Bayes, ANN (MLP), K-Means"),
        ("Top Performing Model", "ANN (MLP 64-32): 73.55% Accuracy | 0.7245 F1-Score | 0.8020 ROC-AUC"),
    ], columns=["Project Attribute", "Details"])
    add_styled_table(doc, meta_df, col_widths=[2.0, 4.5])
    doc.add_page_break()

    # ------------------------------------------------------------------
    # Section 1: Problem Definition, Objectives & Dataset Selection
    # ------------------------------------------------------------------
    doc.add_heading("1. Problem Definition, Objectives & Dataset Selection (Module 1)", level=1)
    doc.add_paragraph(
        "Cardiovascular diseases (CVDs) are the leading cause of mortality worldwide. Early screening "
        "from routinely collected clinical vitals—age, height, weight, systolic and diastolic blood pressure, "
        "cholesterol, glucose, and lifestyle factors—enables timely preventive intervention. This project frames "
        "CVD screening as a binary classification task (cardio = 1 for CVD present, 0 for absent), complemented "
        "by unsupervised patient risk segmentation."
    )
    doc.add_heading("1.1 Objectives", level=2)
    for obj in [
        "Select and validate a real-world clinical dataset exceeding 18,000 valid records.",
        "Conduct comprehensive Module 2 Exploratory Data Analysis (univariate, bivariate, multivariate statistics), noise removal, domain feature engineering, feature selection, and PCA dimensionality reduction.",
        "Implement, tune, and compare five supervised algorithms from Modules 3 & 4 (Logistic Regression, Weighted KNN, Decision Tree, Gaussian Naive Bayes, and Artificial Neural Network) alongside Module 5 K-Means Clustering.",
        "Evaluate models using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and 5-Fold Stratified Cross-Validation.",
        "Justify final model selection, clinical tradeoffs, limitations, and viva design choices.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    doc.add_heading("1.2 Dataset Justification", level=2)
    doc.add_paragraph(
        f"The Cardiovascular Disease dataset contains {eda_summary['cleaning_log']['raw_rows']:,} patient records "
        f"and {eda_summary['cleaning_log']['raw_columns']} raw attributes. After removing exact duplicates and "
        f"physiologically corrupted readings, {eda_summary['cleaning_log']['valid_rows_after_cleaning']:,} valid "
        f"records remain ({eda_summary['cleaning_log']['percent_retained']}% retained), exceeding the 18,000-record "
        f"minimum by 3.8x. Classes are naturally balanced: 34,646 negative (50.52%) and 33,927 positive (49.48%)."
    )

    # ------------------------------------------------------------------
    # Section 2: Data Understanding, Cleaning & Feature Engineering
    # ------------------------------------------------------------------
    doc.add_heading("2. Data Preprocessing & Feature Engineering (Module 2)", level=1)
    doc.add_heading("2.1 Raw Descriptive Statistics & Data Quality Issues", level=2)
    doc.add_paragraph(
        "Raw inspection identified zero explicit NaNs, 24 exact duplicate rows, and severe physiological noise: "
        "negative blood pressures (ap_hi min = -150, ap_lo min = -70), extreme sensor typos (ap_hi max = 16,020, "
        "ap_lo max = 11,000), 1,236 records with inverted blood pressure (ap_lo >= ap_hi), and implausible "
        "height (min 55 cm) or weight (min 10 kg) anomalies."
    )
    add_styled_table(doc, raw_stats)

    doc.add_heading("2.2 Cleaning Rules & Cleaned Feature Statistics", level=2)
    doc.add_paragraph(
        "We removed 24 duplicate records, 1,378 noisy blood pressure/anthropometric records (ap_hi outside 60–250 mmHg, "
        "ap_lo outside 30–200 mmHg, ap_lo >= ap_hi, height outside 120–220 cm, weight outside 30–200 kg), and 25 extreme "
        "BMI outliers (<12 or >60), yielding 68,573 valid records. All modeling pipelines also include "
        "SimpleImputer(strategy='median') inside scikit-learn Pipelines to guard against missing inference inputs."
    )
    add_styled_table(doc, clean_stats)

    doc.add_heading("2.3 Domain Feature Engineering (17 Final Features)", level=2)
    for feat_desc in [
        "age_years = age / 365.25 (converts days to interpretable years).",
        "bmi = weight / (height / 100)^2 (body mass index).",
        "pulse_pressure = ap_hi - ap_lo (arterial stiffness marker).",
        "mean_arterial_pressure = ap_lo + pulse_pressure / 3 (organ perfusion pressure).",
        "gender_male: binary indicator derived from gender encoding.",
        "is_hypertensive: binary Stage-2 hypertension indicator (ap_hi >= 140 or ap_lo >= 90).",
        "metabolic_risk_score: composite count of elevated cholesterol, elevated glucose, and obesity (BMI >= 30).",
        "lifestyle_risk_score: composite count of smoking, alcohol intake, and physical inactivity.",
    ]:
        doc.add_paragraph(feat_desc, style="List Bullet")

    add_figure(doc, "01_target_and_categorical_distributions.png", "Figure 1: Target Class Distribution and Categorical Risk Factors vs CVD.")
    add_figure(doc, "02_univariate_boxplots_before_after.png", "Figure 2: Blood Pressure Distributions Before vs After Noise Cleaning.")
    add_figure(doc, "03_univariate_histograms_kde.png", "Figure 3: Univariate Histograms and KDE Plots by CVD Class.")
    add_figure(doc, "04_bivariate_correlation_heatmap.png", "Figure 4: Multivariate Correlation Heatmap Across All 17 Features.")
    add_figure(doc, "05_pca_dimensionality_reduction.png", "Figure 5: PCA Scree Plot (9 Components for 90% Variance) and 2D Projection.")
    add_figure(doc, "06_feature_importance_mutual_info.png", "Figure 6: Mutual Information and Decision Tree Gini Feature Importance.")

    # ------------------------------------------------------------------
    # Section 3: Model Building & Syllabus Algorithm Selection
    # ------------------------------------------------------------------
    doc.add_heading("3. Model Building & Syllabus Algorithms (Modules 3 & 4)", level=1)
    doc.add_paragraph(
        f"The 68,573 valid records were split via an 80/20 Stratified Split into {metrics_summary['train_records']:,} "
        f"training records and {metrics_summary['test_records']:,} held-out test records. Every model uses a leak-free "
        "scikit-learn Pipeline evaluated with 5-Fold Stratified Cross-Validation."
    )
    for alg_desc in [
        "Logistic Regression (Module 3): Interpretable linear probabilistic baseline modeling log-odds with StandardScaler.",
        "Weighted K-Nearest Neighbors (Module 3): Distance-weighted similarity classifier (w = 1/d). Tuned across k in [5, 11, 21, 35, 51] and compared directly against Uniform KNN; k=51 was selected.",
        "Decision Tree Classifier (Module 3): Non-linear rule induction tuned across Gini vs Entropy and max_depth in [4, 6, 8, 10, 12]; Entropy with max_depth=8 achieved peak validation ROC-AUC (0.7933).",
        "Gaussian Naive Bayes (Module 4): Bayes-theorem classifier for continuous attributes assuming Gaussian class-conditional likelihoods.",
        "Artificial Neural Network — MLPClassifier (Module 4): Multi-Layer Perceptron with (64, 32) ReLU hidden layers, L2 regularization (alpha=0.001), and early stopping.",
    ]:
        doc.add_paragraph(alg_desc, style="List Bullet")

    add_figure(doc, "07_knn_k_tuning_and_weighted_vs_uniform.png", "Figure 7: Uniform vs Weighted KNN Validation Accuracy Across k.")
    add_figure(doc, "08_decision_tree_visualization.png", "Figure 8: Top 3 Decision Levels of Tuned Decision Tree (Entropy, max_depth=8).")

    # ------------------------------------------------------------------
    # Section 4: Experimental Results & Unsupervised Clustering
    # ------------------------------------------------------------------
    doc.add_heading("4. Model Evaluation, Results & Clustering (Modules 4 & 5)", level=1)
    doc.add_heading("4.1 Comparative Supervised Model Metrics (Test Set: 13,715 Records)", level=2)
    add_styled_table(doc, metrics_df)

    doc.add_paragraph(
        "Key Findings: ANN (MLP 64-32) achieved the best overall performance across Test Accuracy (73.55%), "
        "Recall (70.29%), F1-Score (0.7245), ROC-AUC (0.8020), and 5-Fold CV Accuracy (73.29% +/- 0.34%), with "
        "no overfitting (Train Acc 73.51% vs Test Acc 73.55%). Decision Tree ranked second (0.7963 ROC-AUC) while "
        "offering transparent rules. Logistic Regression achieved the highest Precision (76.66%). Weighted KNN "
        "exhibited 99.93% training accuracy due to infinite 1/d weights on zero-distance neighbors while generalizing "
        "at 72.55%. Gaussian Naive Bayes trailed slightly (0.7799 ROC-AUC) because correlated blood pressure features "
        "violate its conditional independence assumption."
    )

    add_figure(doc, "09_confusion_matrices.png", "Figure 9: Test Set Confusion Matrices Across All 5 Supervised Models.")
    add_figure(doc, "10_roc_curves_comparison.png", "Figure 10: ROC Curve Comparison Across All 5 Supervised Models.")
    add_figure(doc, "11_model_comparison_metrics.png", "Figure 11: Multi-Metric Performance Comparison Bar Chart.")

    doc.add_heading("4.2 Unsupervised Patient Risk Segmentation: K-Means (Module 5)", level=2)
    doc.add_paragraph(
        "Applying K-Means clustering (k=2..6) on standardized clinical indicators yielded peak Silhouette Score at k=3 "
        "(0.3044). Without using target labels, K-Means discovered three distinct risk phenotypes whose actual CVD "
        "prevalence escalates from 32.9% (Cluster 2: Normotensive Low Risk, n=42,475) to 61.7% (Cluster 0: Metabolic "
        "Risk, n=6,965) and 81.8% (Cluster 1: High Hypertensive Risk, n=19,133)."
    )
    add_styled_table(doc, cluster_df)
    add_figure(doc, "12_kmeans_clustering_analysis.png", "Figure 12: K-Means Elbow Plot, Silhouette Scores, and Cluster CVD Prevalence.")

    # ------------------------------------------------------------------
    # Section 5: Final Model Selection, Limitations & Viva Defense
    # ------------------------------------------------------------------
    doc.add_heading("5. Final Model Justification, Limitations & Conclusions", level=1)
    doc.add_paragraph(
        "Final Selected Model: ANN (MLP 64-32) is selected for deployment because medical screening prioritizes "
        "Recall (70.29%) and discrimination (ROC-AUC 0.8020) to minimize missed high-risk patients. Where clinicians "
        "require explicit threshold explanations, the tuned Decision Tree (0.7963 ROC-AUC) complements the neural model."
    )
    doc.add_heading("5.1 Limitations", level=2)
    for lim in [
        "Lifestyle variables (smoking, alcohol, physical activity) are self-reported binary flags.",
        "Cholesterol and glucose are recorded in 3 ordinal tiers rather than continuous mg/dL lab values, bounding peak accuracy around ~74%.",
        "The dataset is cross-sectional without longitudinal follow-up timestamps.",
    ]:
        doc.add_paragraph(lim, style="List Bullet")

    doc.add_heading("5.2 Key Viva Q&A Summary", level=2)
    viva_qa = [
        ("Why remove 1,427 noisy rows instead of imputing them?",
         "Negative BPs (-150 mmHg), typos like 16,020 mmHg, and inverted readings (ap_lo >= ap_hi) are corrupted measurements; removing 2.04% leaves 68,573 clean records without distorting distributions."),
        ("Why put StandardScaler inside a scikit-learn Pipeline?",
         "Scaling before splitting leaks test mean and variance into training; Pipelines fit scaling strictly on each training fold."),
        ("Why does Weighted KNN show 99.93% Train Accuracy?",
         "Inverse-distance weighting assigns infinite weight (1/0) to identical training neighbors, memorizing training points while generalizing at 72.55%."),
        ("Why prioritize Recall and ROC-AUC in Healthcare?",
         "False Negatives miss at-risk patients who need clinical follow-up, carrying higher clinical risk than False Positives."),
    ]
    for q, a in viva_qa:
        p = doc.add_paragraph()
        rq = p.add_run(f"Q: {q}\n")
        rq.bold = True
        p.add_run(f"A: {a}")

    doc.save(str(DOCX_PATH))
    print(f"Word report generated successfully: {DOCX_PATH}")


if __name__ == "__main__":
    main()
