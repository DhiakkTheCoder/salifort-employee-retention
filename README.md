# Salifort Motors: Predicting Employee Turnover

**Capstone project for the [Google Advanced Data Analytics Professional Certificate](https://www.coursera.org/professional-certificates/google-advanced-data-analytics)**

This project uses machine learning to predict whether an employee will leave the company and to find what drives turnover, so that HR can take action before good people leave.

![Python](https://img.shields.io/badge/Python-3-blue) ![pandas](https://img.shields.io/badge/pandas-data%20wrangling-150458) ![scikit--learn](https://img.shields.io/badge/scikit--learn-modelling-F7931E) ![XGBoost](https://img.shields.io/badge/XGBoost-champion%20model-189AB4)

Preview of Jupyter Notebook >>> [![View notebook on nbviewer](https://img.shields.io/badge/view%20notebook-nbviewer-orange)](https://nbviewer.org/github/DhiakkTheCoder/salifort-employee-retention/blob/main/Salifort_Motors_employee_retention.ipynb)

---

## Business problem

Salifort Motors' HR department collected data on its employees and wanted to know **what's likely to make an employee leave the company?**

Finding, interviewing and hiring new employees is time-consuming and expensive. A model that predicts who is likely to leave, and explains why, would help HR focus its retention efforts where they matter most.

## Dataset

- **Source:** [HR Analytics and Job Prediction (Kaggle)](https://www.kaggle.com/datasets/mfaisalqureshi/hr-analytics-and-job-prediction)
- **Size:** 14,999 rows × 10 columns. After removing 3,008 duplicate rows, **11,991 employees** remain.
- **Target:** `left` (1 = left the company, 0 = stayed). **16.6%** of employees left.

| Variable | Description |
|---|---|
| `satisfaction_level` | Employee-reported job satisfaction (0–1) |
| `last_evaluation` | Score of last performance review (0–1) |
| `number_project` | Number of projects the employee contributes to |
| `average_monthly_hours` | Average hours worked per month |
| `tenure` | Years with the company |
| `work_accident` | Whether the employee had an accident at work |
| `promotion_last_5years` | Whether the employee was promoted in the last 5 years |
| `department` | Employee's department |
| `salary` | Salary level (low / medium / high) |

## Approach

The project follows Google's **PACE** framework (Plan, Analyze, Construct, Execute):

1. **Plan:** understood the business problem, cleaned the data (renamed columns, removed duplicates, checked missing values and outliers).
2. **Analyze:** ran EDA to find the relationships between workload, satisfaction, tenure, evaluation, promotion and turnover.
3. **Construct:** built and compared two approaches:
   - **Logistic regression** as an interpretable baseline (tenure outliers removed, assumptions checked)
   - **Tree-based models** (decision tree, random forest, XGBoost) tuned with 4-fold cross-validated grid search
   - A **second round** without `satisfaction_level`, with hours simplified into an `overworked` flag, to check for **data leakage** and test the model with features HR can realistically collect
4. **Execute:** evaluated the champion model on a held-out test set, interpreted feature importance and wrote business recommendations.

The [notebook](Salifort_Motors_employee_retention.ipynb) includes notes under every chart and **thought-process notes** at each step explaining why each decision was made.

## Key findings

### 1. Workload is the clearest driver of turnover

![Monthly hours by number of projects](images/projects_workload.png)

- Everyone with **7 projects left**, and 45% of those with 6 projects left.
- Employees with **3 projects** almost never leave (1.1%).
- Employees with only 2 projects also left at a high rate (54%), and those who left worked fewer hours than those who stayed, which suggests they were underused or disengaged.

### 2. Leavers fall into three distinct groups

![Monthly hours vs satisfaction level](images/hours_vs_satisfaction.png)

- **Burned out:** satisfaction close to 0.1 and 240–310 hours a month. **All 163 employees working more than 290 hours a month left.**
- **Disengaged:** satisfaction around 0.35–0.45 and fewer hours than a normal 40-hour week.
- **Satisfied but left:** satisfaction 0.7–0.9 and long hours, possibly leaving for better offers.
- 69% of all employees work more than a standard 40-hour week (166.67 hours a month).

### 3. Turnover peaks at 4–5 years tenure

![Satisfaction and turnover by tenure](images/tenure.png)

- Leaving is rare at 2 years (1.1%) but rises to **45% at 5 years**.
- Employees who left at 4 years were extremely unhappy (median satisfaction **0.10**).
- Nobody with 7 or more years tenure left.

### 4. Long hours aren't rewarded with promotion

![Monthly hours by promotion](images/promotion.png)

- Only **1.7%** of employees were promoted in the last 5 years.
- Only 36 of the 2,410 employees working more than 250 hours a month were promoted.
- Promoted employees left at 3.9%, compared with 16.8% of those who weren't promoted.

## Model results

Test set performance:

| Model | Precision | Recall | F1 | Accuracy | AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.441 | 0.261 | 0.328 | 0.819 | 0.882 |
| **XGBoost, all features (champion)** | **0.975** | **0.926** | **0.950** | **0.984** | **0.987** |
| XGBoost, without satisfaction (round 2) | 0.898 | 0.882 | 0.890 | 0.964 | 0.971 |

- **Logistic regression** looks fine on accuracy (82%), but only because most employees stay. It catches just **26% of leavers**, because the relationships in the data are non-linear (for example, both too few *and* too many projects lead to leaving).
- **XGBoost** catches **93% of leavers**, and 97.5% of its "will leave" predictions are correct.
- Even **without satisfaction scores**, XGBoost still catches 88% of leavers. This shows the model isn't relying only on potentially leaky features and can work with data HR already tracks.

![Confusion matrices for the champion models](images/confusion_matrices.png)

### What drives the predictions

![Feature importance](images/feature_importance.png)

Without satisfaction scores, the most important features are **number of projects, tenure, being overworked (more than 175 hours/month) and last evaluation**. Department and salary matter much less.

## Recommendations

1. **Cap the number of projects** employees work on at the same time, and pay close attention to anyone with 6 or more.
2. **Investigate the 4-year mark:** find out why satisfaction drops there, and consider promotions or clear career paths for employees at 4–5 years.
3. **Either reward long hours or stop requiring them**, and make overtime pay policies clear.
4. **Make workload and time-off expectations explicit.**
5. **Don't reserve high evaluations for people working 200+ hours a month.** Reward contribution fairly.
6. **Hold company-wide and team-level discussions** to understand and improve the work culture.

## Ethical considerations

- Predictions are probabilities, not certainties about individuals. The model should only be used to **offer support** (for example, a workload check-in or career conversation), never to penalise or push out employees flagged as likely to leave.
- A false positive used unfairly could *cause* the turnover it was meant to prevent.
- Employee data and model outputs should be kept confidential, with limited access.
- The findings show associations, not proof of why any individual left.

## Limitations and next steps

- The round 1 scores may be inflated by data leakage. The round 2 model is more realistic for production use.
- The sharp, rectangular clusters in the data suggest it may be synthetic or manipulated, so results should be validated on real, recent data.
- **Next steps:** add features such as hours per project and time since last promotion, tune the decision threshold for higher recall, and use K-means clustering to explore the three leaver groups.

## Repository structure

```
├── README.md
├── Salifort_Motors_employee_retention.ipynb   # Full analysis (PACE), with notes and outputs
├── HR_capstone_dataset.csv                    # Dataset (from Kaggle)
├── requirements.txt
└── images/                                    # Charts used in this README
```

## How to run

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook Salifort_Motors_employee_retention.ipynb
```

The notebook runs from top to bottom in about 2–3 minutes. Most of that time is the grid searches.

## Tools

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost · Jupyter

## Author

**Ahmad Dhia'riz bin Mohammad Zairin**
[LinkedIn](https://www.linkedin.com/in/ahmad-dhia-riz) · [GitHub](https://github.com/DhiakkTheCoder)
