# Employee Attrition Prediction

**English** · [Versão em português](README.md)

Predicting which employees are at risk of leaving — and, more importantly,
understanding **why** — with exploratory analysis and machine learning in Python.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

## Business problem

Employee turnover is one of HR's most expensive problems: recruiting,
onboarding and lost productivity typically cost a large fraction of the role's
annual salary, and the damage compounds when experienced people leave. Most
companies only react *after* a resignation. This project asks two questions:

1. **Who is at risk?** Can we estimate each employee's probability of leaving
   from HR data (role, pay, tenure, overtime, satisfaction)?
2. **Why?** Which factors drive attrition, and what can HR actually do about them?

Coming from an HR background, I built this project to connect the modeling to
decisions HR teams can realistically take — workload, onboarding, pay bands and
retention instruments — not just to maximize a metric.

## Dataset

**IBM HR Analytics Employee Attrition & Performance** — a **fictional sample
dataset created by IBM data scientists** (1,470 employees × 35 columns;
attrition rate **16.1%**). It does not describe real employees of any company.

- Source: [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- The CSV is **not redistributed** in this repo; the code downloads it at
  runtime into `data/` (see [`data/SOURCE.md`](data/SOURCE.md)).

## Key findings (EDA)

![Attrition by overtime and job role](images/attrition_by_overtime_and_role.png)

- **Overtime is the strongest categorical signal:** employees working overtime
  leave at **30.5%**, roughly **3×** the rate of those who don't (10.4%).
- **Sales Representatives are the highest-risk role (39.8%)**, followed by
  Laboratory Technicians (23.9%) and Human Resources staff (23.1%). Research
  Directors (2.5%) and Managers (4.9%) rarely leave. Sales is the
  highest-attrition department (20.6% vs. 13.8% in R&D).
- **The first year is critical:** attrition is **34.9%** at 0–1 years of tenure
  and falls steadily to 8.1% after 10+ years.
- **Pay matters at the bottom:** the lowest income quartile leaves at **29.3%**,
  vs. ~10% in the top half. Leavers' median monthly income is 3,202 vs. 5,204
  for stayers, and they are younger (median age 32 vs. 36).

![Income, tenure and age by attrition](images/income_tenure_age_by_attrition.png)

- **Satisfaction and equity protect:** low job satisfaction (level 1) leaves at
  22.8% vs. 11.3% at level 4; employees with **no stock options** leave at
  24.4% vs. 9.4% with stock option level 1.
- Frequent business travel (24.9%) and single marital status (25.5%) correlate
  with higher attrition — correlations to interpret carefully, never levers
  for HR action (see Limitations & ethics).

## Modeling approach

- **Cleaning:** dropped constant/identifier columns (`EmployeeCount`,
  `EmployeeNumber`, `Over18`, `StandardHours`); no missing values or duplicates.
- **Preprocessing pipeline** (fit on training data only, to avoid leakage):
  median imputation + standard scaling for numeric features; most-frequent
  imputation + one-hot encoding for categoricals.
- **Split:** stratified 80/20 train/test (1,176 / 294 rows; 47 leavers in test),
  preserving the 16.1% positive rate.
- **Models compared:** Logistic Regression (`class_weight="balanced"`),
  Random Forest (`class_weight="balanced_subsample"`, 400 trees) and
  HistGradientBoosting. Class weighting forces attention on the minority
  "leaves" class — accuracy would be meaningless here (predicting "nobody
  leaves" is already ~84% accurate).
- **Evaluation:** 5-fold stratified cross-validation (ROC-AUC) on the training
  set; ROC-AUC, PR-AUC, recall, precision, F1 and confusion matrix on the
  held-out test set at threshold 0.5.

## Results

| Model | CV ROC-AUC (train) | Test ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.827 ± 0.028** | **0.803** | **0.561** | **0.638** | 0.349 | **0.451** |
| Random Forest | 0.807 ± 0.030 | 0.788 | 0.437 | 0.106 | 0.625 | 0.182 |
| HistGradientBoosting | 0.803 ± 0.029 | 0.775 | 0.492 | 0.213 | 0.714 | 0.328 |

![ROC curves](images/roc_curves.png)

**Logistic Regression wins** on ranking quality and, thanks to class weighting,
catches **63.8% of actual leavers** (30 of 47) at threshold 0.5, with 56 false
alarms among 247 stayers. The tree models rank reasonably but are conservative
at 0.5 (Random Forest flags only 5 of 47 leavers). For an HR early-warning use
case, **recall matters most** — missing a future leaver costs far more than a
false alarm that triggers a retention conversation — so the balanced logistic
regression is the practical choice, with the threshold tuned to HR's capacity
to act.

![Confusion matrix](images/confusion_matrix.png)

## Top drivers of attrition

![Feature importance](images/feature_importance.png)

Random Forest importance and logistic-regression coefficients agree:
**monthly income, age, total working years, tenure at the company, overtime,
stock options, distance from home and job role** dominate. Directionally,
Laboratory Technician / Sales Representative roles, frequent travel and
overtime push risk up; senior research roles, no overtime, more experience
and higher satisfaction pull it down. (A few numeric coefficients flip sign
versus raw EDA due to collinearity — interpret individual coefficients
cautiously.)

## HR recommendations

1. **Fix overtime first.** 30.5% attrition among overtime workers is a
   workload/staffing problem before it is a prediction problem: cap sustained
   overtime and rebalance or hire in Sales and Lab Technician teams.
2. **Protect the first two years.** With 34.9% attrition in year one, invest in
   structured onboarding, a buddy/mentor, 30-60-90 day check-ins and an early
   career-path conversation.
3. **Review pay bands at the bottom.** The lowest income quartile (29.3%
   attrition) — especially Sales Representatives (39.8%) — is cheaper to
   market-adjust than to perpetually backfill.
4. **Use retention instruments.** Even small stock-option grants (24.4% → 9.4%
   attrition) create a concrete reason to stay.
5. **Act on satisfaction signals.** Pulse surveys plus manager follow-up turn
   model flags into supportive conversations about workload and development.
6. **Use the model as an early-warning list, not a label.** Flagged employees
   should receive support, never penalties; retrain periodically and audit
   predictions for fairness.

## How to run

```bash
git clone https://github.com/Fabiano0306/employee-attrition-prediction.git
cd employee-attrition-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train all models and print metrics (downloads the dataset on first run)
python src/train.py

# Or explore the full analysis
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

## Repository structure

```
employee-attrition-prediction/
├── README.md
├── requirements.txt
├── data/
│   └── SOURCE.md                  # dataset origin (CSV downloaded at runtime)
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # EDA + modeling, fully executed
├── src/
│   └── train.py                   # reproducible training + metrics
└── images/                        # charts used in this README
```

## Limitations & ethics

- The data is a **fictional IBM sample**; results demonstrate method, not any
  real workforce, and should not be quoted as labor-market facts.
- There is **no time dimension**: the model predicts "ever left", not "leaves
  within the next 6 months", which is what an operational HR system needs.
- **Correlation is not causation.** Variables like marital status or age must
  never drive decisions about individuals; a production model should exclude
  protected attributes, be audited for fairness across groups, and be used
  only to *offer support* (workload review, development, pay equity checks) —
  never for punitive or discriminatory action.
- With 237 positive cases, metrics carry variance; cross-validation and a
  held-out test set are used, but small differences between models should not
  be over-interpreted.

## Author

**Fabiano Costa** — aspiring data scientist (postgraduate student in Data
Science & AI) with an HR/management background, based in Taubaté/SP, Brazil.
Creator of [LembreiPaguei](https://lembretedecontas.com.br).

[LinkedIn](https://www.linkedin.com/in/fabiano-costa-dev) ·
[GitHub](https://github.com/Fabiano0306)
