# Cardiovascular Disease Risk Prediction Using Machine Learning

**Comprehensive Project Report (Syllabus Modules 1–5)**

---

## Executive Summary

Cardiovascular diseases (CVDs) remain the leading cause of mortality globally, making early, low-cost risk screening from routine clinical vitals a high-impact real-world Machine Learning problem. In this project, we design, implement, evaluate, and compare an end-to-end Machine Learning pipeline on the **Cardiovascular Disease Dataset** (`70,000` raw patient records; **`68,573` valid patient records** after noise and anomaly removal — exceeding the `18,000`-record minimum requirement by **3.8×**).

Following the complete Machine Learning workflow (Modules 1–5):
- **Data Cleaning & Feature Engineering (Module 2):** Removed `24` exact duplicates, `1,378` noisy/physiologically impossible blood pressure and anthropometric records, and `25` extreme BMI anomalies, retaining `68,573` valid records (`97.96%`). Engineered `8` clinically grounded features (`age_years`, `bmi`, `pulse_pressure`, `mean_arterial_pressure`, `gender_male`, `is_hypertensive`, `metabolic_risk_score`, `lifestyle_risk_score`), analyzed descriptive statistics, correlation structure, Mutual Information, and PCA dimensionality reduction (`9` components explain `90%` variance).
- **Supervised Learning Comparison (Modules 3 & 4):** Implemented and tuned **five** syllabus algorithms using leak-free `scikit-learn` pipelines (`SimpleImputer`, `StandardScaler`) and `5`-fold Stratified Cross-Validation on `54,858` training records and `13,715` held-out test records:
  1. **Artificial Neural Network (`MLPClassifier`, 64–32 hidden layers)** — **Best Overall Model** (`73.55%` Test Accuracy, `0.7029` Recall, `0.7245` F1-Score, `0.8020` ROC-AUC, `73.29% ± 0.34%` 5-Fold CV).
  2. **Decision Tree (`entropy`, `max_depth=8`)** (`73.08%` Test Accuracy, `0.7168` F1-Score, `0.7963` ROC-AUC).
  3. **Logistic Regression** (`73.00%` Test Accuracy, `0.7666` Precision, `0.7053` F1-Score, `0.7949` ROC-AUC).
  4. **Weighted K-Nearest Neighbors (`k=51`, distance-weighted)** (`72.55%` Test Accuracy, `0.7120` F1-Score, `0.7880` ROC-AUC).
  5. **Gaussian Naïve Bayes** (`71.66%` Test Accuracy, `0.6893` F1-Score, `0.7799` ROC-AUC).
- **Unsupervised Learning (Module 5):** Applied **K-Means Partitional Clustering** (`k=2..6`), identifying `k=3` (`Silhouette Score = 0.3044`) as optimal and uncovering three clinically distinct risk tiers whose actual CVD prevalence rises sharply from **`32.9%`** (Low-Risk Normotensive Cohort) to **`61.7%`** (Metabolic-Risk Cohort) and **`81.8%`** (High Hypertensive Cohort).

---

## 1. Problem Definition, Objectives & Dataset Selection (Module 1)

### 1.1 Real-World Problem Statement
Early identification of patients at elevated risk of cardiovascular disease is frequently delayed until acute clinical events occur. Standard clinical encounters routinely record basic vitals and blood panel markers (age, height, weight, systolic/diastolic blood pressure, cholesterol, glucose) alongside lifestyle habits (smoking, alcohol consumption, physical activity). The objective is to formulate a **binary supervised classification model** ($\hat{y} \in \{0, 1\}$, where $1$ denotes CVD presence) supplemented by **unsupervised risk phenotyping** to assist preventive screening.

### 1.2 Project Objectives
1. Acquire and validate a large-scale real-world clinical dataset exceeding `18,000` valid records.
2. Perform systematic Module 2 exploratory data analysis (univariate, bivariate, multivariate statistics), noise removal, feature engineering, feature selection, and PCA dimensionality reduction.
3. Implement, tune, and compare **five supervised algorithms** across Modules 3 and 4 (`Logistic Regression`, `Weighted KNN`, `Decision Tree`, `Gaussian Naïve Bayes`, `ANN/MLP`) plus **K-Means Clustering** (Module 5).
4. Evaluate all models using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and 5-Fold Stratified Cross-Validation.
5. Select and justify the final clinical screening model and document design tradeoffs, limitations, and viva defenses.

### 1.3 Dataset Selection & Justification
- **Dataset:** Cardiovascular Disease Dataset (OpenML `data_id=45547`; 70,000 patient examinations, 12 attributes).
- **Justification:**
  - **Scale (>18,000 requirement):** Provides `70,000` raw records and **`68,573` valid records** after cleaning (`54,858` training + `13,715` testing), ensuring statistically reliable generalization.
  - **Realistic Data Quality Challenges:** Contains exact duplicates, negative blood pressure readings (`-150`, `-70`), extreme sensor/entry typos (`16,020` mmHg), inverted pressures (`ap_lo >= ap_hi`), and extreme anthropometric outliers (`55 cm`, `10 kg`).
  - **Balanced Classes:** `34,646` negative (`50.52%`) and `33,927` positive (`49.48%`) valid records, avoiding synthetic oversampling artifacts.
  - **Syllabus Alignment:** Continuous physiological attributes support Gaussian Naïve Bayes, distance scaling for Weighted KNN, linear probability modeling for Logistic Regression, rule induction for Decision Trees, non-linear representation in ANN, and K-Means clustering.

---

## 2. Understanding Data, Preprocessing & Feature Engineering (Module 2)

### 2.1 Descriptive Statistics (Raw vs. Cleaned)

**Raw Continuous Attributes (`N = 70,000`, Nulls = `0`, Duplicates = `24`):**

| Feature | Mean | Median | Std Dev | IQR | Min | Max | Skewness | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `age` (days) | 19,468.866 | 19,703.0 | 2,467.252 | 3,663.0 | 10,798.0 | 23,713.0 | -0.307 | -0.823 |
| `height` (cm) | 164.359 | 165.0 | 8.210 | 11.0 | 55.0 | 250.0 | -0.642 | 7.943 |
| `weight` (kg) | 74.206 | 72.0 | 14.396 | 17.0 | 10.0 | 200.0 | 1.012 | 2.587 |
| `ap_hi` (mmHg) | 128.817 | 120.0 | 154.011 | 20.0 | -150.0 | 16,020.0 | 85.294 | 7,579.533 |
| `ap_lo` (mmHg) | 96.630 | 80.0 | 188.473 | 10.0 | -70.0 | 11,000.0 | 32.113 | 1,425.813 |

Notice the massive skewness (`85.294`) and kurtosis (`7,579.533`) in raw `ap_hi` caused by entry errors such as `16,020` and `-150`.

### 2.2 Data Cleaning Pipeline
The following deterministic physiological validation rules were applied:
1. **Exact Duplicate Removal:** Removed `24` duplicate rows.
2. **Blood Pressure Validity:** Removed `228` rows with `ap_hi < 60` or `ap_hi > 250`, `1,006` rows with `ap_lo < 30` or `ap_lo > 200`, and `1,236` rows with inverted blood pressure (`ap_lo >= ap_hi`) (overlapping noisy records totaled `1,378` removed rows, including `53` implausible `height` `< 120` or `> 220` cm and `7` implausible `weight` `< 30` or `> 200` kg).
3. **BMI Bounds Check:** Computed BMI and removed `25` extreme BMI outliers (`< 12` or `> 60` kg/m²).
4. **Final Valid Dataset:** **`68,573` valid records (`97.96%` retained)**.
5. **Inference Safeguard:** All model pipelines include `SimpleImputer(strategy='median')` inside `scikit-learn` `Pipeline` objects to handle potential missing values at deployment without data leakage.

**Cleaned & Engineered Continuous Attributes (`N = 68,573`):**

| Feature | Mean | Median | Std Dev | IQR | Min | Max | Skewness | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `age_years` | 53.291 | 53.94 | 6.757 | 10.04 | 29.56 | 64.92 | -0.306 | -0.825 |
| `height` | 164.418 | 165.00 | 7.906 | 11.00 | 120.00 | 207.00 | 0.033 | 0.572 |
| `weight` | 74.093 | 72.00 | 14.212 | 17.00 | 30.00 | 200.00 | 0.940 | 2.039 |
| `bmi` | 27.446 | 26.35 | 5.198 | 6.24 | 12.25 | 59.52 | 1.176 | 2.328 |
| `ap_hi` | 126.675 | 120.00 | 16.691 | 20.00 | 60.00 | 240.00 | 0.934 | 1.848 |
| `ap_lo` | 81.303 | 80.00 | 9.466 | 10.00 | 30.00 | 182.00 | 0.360 | 2.192 |
| `pulse_pressure` | 45.372 | 40.00 | 11.676 | 10.00 | 5.00 | 140.00 | 1.321 | 3.582 |
| `mean_arterial_pressure` | 96.426 | 93.33 | 11.060 | 10.00 | 46.67 | 186.67 | 0.618 | 1.686 |

### 2.3 Feature Engineering (17 Final Features)
- `age_years = age / 365.25` (human-interpretable age in years).
- `bmi = weight / (height / 100)^2` (obesity indicator).
- `pulse_pressure = ap_hi - ap_lo` (arterial stiffness marker).
- `mean_arterial_pressure = ap_lo + (pulse_pressure / 3)` (average organ perfusion pressure).
- `gender_male = 1 if gender == 2 else 0` (binary encoding).
- `is_hypertensive = 1 if (ap_hi >= 140 or ap_lo >= 90) else 0` (clinical Stage-2 hypertension flag).
- `metabolic_risk_score` (count of elevated cholesterol, elevated glucose, and BMI $\ge 30$).
- `lifestyle_risk_score` (count of smoking, alcohol intake, and physical inactivity).

### 2.4 Bivariate Correlation, Feature Selection & PCA
- **Top Pearson Correlations with `cardio`:** `ap_hi` (`0.4281`), `is_hypertensive` (`0.4123`), `mean_arterial_pressure` (`0.4092`), `ap_lo` (`0.3397`), `pulse_pressure` (`0.3366`), `age_years` (`0.2395`), `metabolic_risk_score` (`0.2232`), `cholesterol` (`0.2214`).
- **Mutual Information (Filter Method, computed on Training Set only):** Top features were `ap_hi` (`0.1168`), `mean_arterial_pressure` (`0.1057`), `is_hypertensive` (`0.0900`), `ap_lo` (`0.0770`), `pulse_pressure` (`0.0717`), and `age_years` (`0.0304`).
- **PCA Dimensionality Reduction:** PC1 explains `26.60%` of variance and PC2 explains `14.47%`; **`9` principal components** capture `90%` of total variance across the 17 standardized features.

*(Visualizations saved in `outputs/plots/01_...` through `06_...`)*

---

## 3. Methodology & ML Algorithms Applied (Modules 3–5)

Data was partitioned via an **80/20 Stratified Split** (`54,858` training records, `13,715` test records) and evaluated with **5-Fold Stratified Cross-Validation**.

1. **Logistic Regression (Module 3 – Regression Analysis):** Models log-odds $P(y=1|x) = \sigma(w^T x + b)$. Chosen as an interpretable linear probabilistic baseline.
2. **Weighted K-Nearest Neighbors (Module 3 – Similarity-Based Learning):** Predicts class via inverse-distance weighted voting ($w_i = 1/d(x, x_i)$). We compared Uniform vs. Weighted KNN across $k \in \{5, 11, 21, 35, 51\}$, selecting `k=51` (`Val_ROC_AUC = 0.7851` for weighted; `0.7910` for uniform). Standardization via `StandardScaler` inside the pipeline prevents large-scale features (e.g., `ap_hi`) from dominating Euclidean distances.
3. **Decision Tree Classifier (Module 3 – Decision Tree Learning):** Recursive partitioning using Information Gain (`entropy`) or Gini Impurity. Grid tuning across `criterion` $\in \{\text{gini}, \text{entropy}\}$ and `max_depth` $\in \{4, 6, 8, 10, 12\}$ (with `min_samples_leaf=50`) selected **`entropy` with `max_depth=8`** (`Val_ROC_AUC = 0.7933`), avoiding deeper-tree overfitting.
4. **Gaussian Naïve Bayes (Module 4 – Bayesian Learning for Continuous Attributes):** Models $P(x_j | y) = \mathcal{N}(x_j; \mu_{j,y}, \sigma_{j,y}^2)$ via Bayes' theorem. Chosen for speed and to directly test how feature correlation impacts the conditional independence assumption.
5. **Artificial Neural Network — `MLPClassifier` (Module 4 – ANN):** Two hidden layers `(64, 32)` with `ReLU` activation, L2 regularization (`alpha=0.001`), and `early_stopping=True`. Chosen to learn non-linear physiological interactions (e.g., age $\times$ blood pressure $\times$ metabolic risk).
6. **K-Means Clustering (Module 5 – Partitional Clustering):** Applied for $k=2..6$ on standardized clinical indicators (`age_years`, `bmi`, `ap_hi`, `ap_lo`, `pulse_pressure`, `cholesterol`, `gluc`) using Elbow Inertia and Silhouette Score.

---

## 4. Experimental Results & Comparative Evaluation

### 4.1 Supervised Model Performance (Test Set: `N = 13,715`)

| Model | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV Acc (± Std) | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ANN (MLP 64-32)** | 0.7351 | **0.7355** | 0.7475 | **0.7029** | **0.7245** | **0.8020** | **0.7329 ± 0.0034** | 4.23 |
| **Decision Tree (`entropy`, `d=8`)** | 0.7379 | 0.7308 | 0.7474 | 0.6886 | 0.7168 | 0.7963 | 0.7315 ± 0.0036 | 0.32 |
| **Logistic Regression** | 0.7278 | 0.7300 | **0.7666** | 0.6531 | 0.7053 | 0.7949 | 0.7277 ± 0.0045 | 0.57 |
| **Weighted KNN (`k=51`)** | 0.9993 | 0.7255 | 0.7403 | 0.6858 | 0.7120 | 0.7880 | 0.7241 ± 0.0044 | **0.17** |
| **Gaussian Naïve Bayes** | 0.7202 | 0.7166 | 0.7532 | 0.6354 | 0.6893 | 0.7799 | 0.7202 ± 0.0056 | 0.23 |

### 4.2 Analytical Interpretation of Results
- **Why ANN (MLP 64-32) Wins:** Achieves the highest **ROC-AUC (`0.8020`)**, highest **Recall (`70.29%`)**, highest **F1-Score (`0.7245`)**, and highest **Test & CV Accuracy (`73.55%` / `73.29%`)**, with virtually identical train (`73.51%`) and test (`73.55%`) accuracy — confirming strong generalization without overfitting. In healthcare screening, maximizing **Recall** and **ROC-AUC** is paramount because False Negatives represent missed high-risk patients.
- **Decision Tree Strengths:** Captures threshold rules cleanly (`ap_hi` accounts for `72.4%` of tree Gini importance, followed by `age_years` at `13.0%` and `cholesterol` at `7.0%`) and ranks second overall (`0.7963` AUC).
- **Why Weighted KNN Has `99.93%` Train Accuracy:** Because inverse-distance weighting assigns $w \to \infty$ when $d \to 0$ on identical or nearly identical training profiles, memorizing the training set while generalizing at `72.55%` on unseen patients.
- **Why Gaussian Naïve Bayes Trails Slightly:** Its conditional independence assumption is violated by correlated blood pressure features (`ap_hi`, `ap_lo`, `pulse_pressure`, `mean_arterial_pressure`, `is_hypertensive`), lowering Recall to `63.54%`.

### 4.3 Unsupervised K-Means Clustering Results (Module 5)
- **Silhouette Scores:** `k=2`: `0.2917`, **`k=3`: `0.3044` (Peak)**, `k=4`: `0.1932`, `k=5`: `0.2043`, `k=6`: `0.2050`.
- **Discovered Patient Phenotypes (`k=3`):**

| Cluster | Patient Count | Mean Age | Mean BMI | Mean BP (`ap_hi`/`ap_lo`) | Mean Chol / Gluc | Actual CVD Rate | Clinical Interpretation |
|---|---:|---:|---:|---|---|---:|---|
| **Cluster 2** | 42,475 | 52.07 yrs | 26.10 | 117.4 / 77.3 mmHg | 1.14 / 1.04 | **32.9%** | Low-Risk Normotensive Cohort |
| **Cluster 0** | 6,965 | 55.48 yrs | 29.10 | 129.4 / 82.8 mmHg | 2.34 / 2.74 | **61.7%** | Metabolic-Risk Cohort (High Chol & Gluc) |
| **Cluster 1** | 19,133 | 55.20 yrs | 29.84 | 146.3 / 89.5 mmHg | 1.51 / 1.09 | **81.8%** | High Hypertensive Cohort |

---

## 5. Final Model Selection Justification, Limitations & Conclusions

### 5.1 Final Model Justification
We select **ANN (`MLPClassifier`, 64–32 architecture)** as the primary deployment model for cardiovascular risk screening because it dominates across **ROC-AUC (`0.8020`)**, **Recall (`0.7029`)**, **F1-Score (`0.7245`)**, and **5-Fold CV Accuracy (`0.7329`)**, while remaining compact (`4.23s` training time on `54,858` records). For clinicians requiring explicit rule-based explanations alongside neural risk scores, the **Decision Tree (`entropy`, `max_depth=8`, `0.7963` AUC)** serves as an interpretable companion explainer.

### 5.2 Limitations & Future Scope
1. **Self-Reported Lifestyle Variables:** `smoke`, `alco`, and `active` are self-reported binary flags subject to reporting bias.
2. **Coarse Lab Measurements:** `cholesterol` and `gluc` are discretized into 3 ordinal tiers rather than continuous mg/dL lab measurements, capping peak accuracy near ~74%.
3. **Cross-Sectional Snapshot:** Data lacks longitudinal follow-up timestamps; future work could incorporate continuous biomarker values and probability threshold calibration for high-sensitivity screening.

### 5.3 Conclusion
This study successfully demonstrated the complete Machine Learning lifecycle on **`68,573` valid clinical records** (well above the `18,000`-row threshold), proving that rigorous domain cleaning, hemodynamic feature engineering, leak-free pipelines, and comparative evaluation across Modules 2–5 yield both accurate risk prediction (`0.8020` ROC-AUC) and clinically meaningful unsupervised risk stratification.

---

## 6. Viva Preparation: Key Questions & Justified Answers

1. **Why did you remove ~1,427 rows instead of imputing them?**  
   *Answer:* Negative blood pressures (`-150` mmHg), readings like `16,020` mmHg, and `ap_lo >= ap_hi` represent sensor/clerical corruption rather than random missingness. Removing `1,427` corrupted rows (`2.04%`) left **`68,573` valid records**, preserving clinical integrity without distorting distributions.
2. **Why is `StandardScaler` inside the `Pipeline` instead of scaling the whole dataset first?**  
   *Answer:* Scaling before `train_test_split` causes **data leakage** from test statistics ($\mu, \sigma$) into training. Wrapping `SimpleImputer` and `StandardScaler` inside a `scikit-learn` `Pipeline` fits statistics strictly on each training fold.
3. **Why did Weighted KNN achieve `99.93%` train accuracy but `72.55%` test accuracy?**  
   *Answer:* With `weights='distance'`, any identical or zero-distance training neighbor gets infinite weight ($1/0$), causing memorization of training points rather than smooth generalization.
4. **Why is Recall / ROC-AUC emphasized over Accuracy alone?**  
   *Answer:* In disease screening, a False Negative (missing a high-risk patient) has far higher clinical cost than a False Positive (follow-up check). ANN achieves the highest Recall (`70.29%`) and ROC-AUC (`0.8020`).
5. **Why did Gaussian Naïve Bayes score slightly lower than ANN and Logistic Regression?**  
   *Answer:* Naïve Bayes assumes conditional independence among features given the class, which is violated by correlated hemodynamic variables (`ap_hi`, `ap_lo`, `pulse_pressure`, `mean_arterial_pressure`).
