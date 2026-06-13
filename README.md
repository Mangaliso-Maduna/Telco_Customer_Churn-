# 📉 Customer Churn Analysis & Prediction
### Telco Customer Churn — End-to-End Classification Project

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Internship](https://img.shields.io/badge/SaiKet%20Systems-Data%20Science%20Internship-blueviolet)

---

## 📌 Overview

Customer churn — when a subscriber stops using a service — is one of the most expensive problems in the telecom industry. Research consistently shows that **acquiring a new customer costs 5× more than retaining an existing one**, making proactive churn prediction a high-ROI data science application.

This project performs a **complete end-to-end churn analysis** on the IBM Telco Customer Churn dataset:

- Cleaning and preparing raw customer data
- Exploratory analysis to uncover which customer behaviours drive churn
- Training and comparing three classification models
- Generating feature importances to explain model decisions
- Translating findings into prioritised business recommendations

> **Central question:** *Which customers are at risk of churning, and what specific actions can the business take to retain them?*

---

## 📂 Project Structure

```
customer-churn-prediction/
│
├── SaiKet_Customer_Churn.ipynb          # Main analysis notebook
├── Telco_Customer_Churn_Dataset.csv     # Raw dataset
└── README.md                            # This file
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| **Rows** | 7,043 customers |
| **Features** | 21 (demographic, service, and billing attributes) |
| **Target** | `Churn` — binary (Yes / No) |
| **Class distribution** | 73.5% retained · 26.5% churned |

### Key Features

| Feature | Type | Description |
|---|---|---|
| `tenure` | Numeric | Months the customer has been with the company |
| `MonthlyCharges` | Numeric | Amount charged per month |
| `TotalCharges` | Numeric | Total amount charged to date |
| `Contract` | Categorical | Month-to-month / One year / Two year |
| `PaymentMethod` | Categorical | Electronic check, mailed check, bank transfer, credit card |
| `InternetService` | Categorical | DSL / Fiber optic / None |
| `OnlineSecurity`, `TechSupport` | Categorical | Whether add-on services are active |
| `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Categorical | Demographic attributes |

> **Note on class imbalance:** The dataset has a 2.8:1 retained-to-churned ratio. A naive model predicting "No Churn" every time would achieve 73.5% accuracy while being completely useless for retention. **F1 Score and Recall are therefore the primary evaluation metrics** in this project.

---

## 🛠️ Methodology

### 1. Data Preparation

- **Dropped `customerID`** — unique identifier with no predictive signal; retaining it would introduce noise.
- **Fixed `TotalCharges` dtype** — stored as string due to blank-space entries (new customers with zero tenure). Replaced `' '` with `NaN`, coerced to float, and dropped the 11 affected rows (~0.16% of data).
- **Label Encoded** all categorical columns for compatibility with scikit-learn models.
- **80/20 train/test split** with `random_state=42` for reproducibility.

### 2. Exploratory Data Analysis

EDA focused on identifying which features visually separate churners from retained customers before any modelling.

**Key EDA findings:**

| Feature | Insight |
|---|---|
| **Tenure** | Customers in their first 12 months churn at a dramatically higher rate. Loyalty compounds over time. |
| **Contract type** | Month-to-month customers dominate the churned class. Two-year contract holders almost never leave. |
| **Payment method** | Electronic check users show the highest churn — possibly due to manual payment friction or lower engagement. |
| **Gender** | Minimal difference in churn rates between male and female customers. |
| **Monthly charges** | Higher monthly charges correlate with increased churn probability. |

A **correlation heatmap** confirms that `tenure`, `Contract`, `MonthlyCharges`, and `TotalCharges` have the strongest linear relationships with churn.

### 3. Model Training

Three models were trained and evaluated to cover a range of complexity and interpretability:

| Model | Rationale |
|---|---|
| **Logistic Regression** | Linear probabilistic baseline; fast; coefficients are directly interpretable as log-odds |
| **Decision Tree** | Rule-based; fully interpretable structure; useful for understanding decision paths |
| **Random Forest** | Ensemble of 100 trees; most robust to overfitting; provides reliable feature importances |

---

## 📈 Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 78.6% | 62.3% | 49.5% | 55.1% | 0.831 |
| Decision Tree | 72.5% | 48.4% | 51.9% | 50.1% | 0.658 |
| **Random Forest** | **79.3%** | **64.4%** | 48.9% | **55.6%** | **0.813** |

**Reading the results:**

- **Logistic Regression** achieves the highest AUC (0.831), meaning it ranks customers by churn risk more reliably than any other model — making it the best choice for a scoring/prioritisation use case.
- **Random Forest** has the best Accuracy, Precision, and F1, making it the strongest binary classifier when a yes/no churn decision is needed.
- **Decision Tree** underperforms both in AUC (0.658) — it overfits to the training data without pruning.
- All three models favour Precision over Recall, meaning they are conservative about flagging churners. In a real retention campaign, **tuning the classification threshold down** would increase Recall (catching more at-risk customers) at the cost of more false alarms.

### Feature Importance (Random Forest)

| Rank | Feature | Importance | Interpretation |
|---|---|---|---|
| 1 | `TotalCharges` | 18.5% | Proxy for customer lifetime value and tenure history |
| 2 | `MonthlyCharges` | 17.8% | Financial pressure — higher bills increase churn risk |
| 3 | `tenure` | 15.5% | Strongest loyalty signal; long-tenure customers rarely leave |
| 4 | `Contract` | 8.1% | Month-to-month = lowest switching cost |
| 5 | `PaymentMethod` | 5.2% | Electronic check users show lower engagement |

> The **top 3 features are all financial or temporal**, collectively accounting for ~52% of the model's predictive power. This suggests churn is driven more by *how long* someone has been a customer and *how much* they pay than by which specific services they use.

---

## 💡 Business Recommendations

Recommendations are ranked by the strength of evidence from both EDA and feature importances.

| Priority | Evidence | Recommendation |
|---|---|---|
| 🔴 **High** | Contract type is the 4th most important feature; month-to-month customers dominate the churned class | Offer targeted discounts or rewards for customers who upgrade to annual or two-year contracts |
| 🔴 **High** | Tenure is the 3rd most important feature; churn spikes sharply in the first 12 months | Launch a structured onboarding programme with milestone check-ins and early loyalty perks at 3, 6, and 12 months |
| 🟠 **Medium** | Payment method is the 5th most important feature; electronic check users churn more | Incentivise switching to automatic card or bank debit — reduces friction and improves payment reliability |
| 🟠 **Medium** | MonthlyCharges is the 2nd most important feature | Introduce flexible, personalised service bundles that reduce perceived monthly cost for at-risk segments |
| 🟡 **Low** | Gender shows near-zero correlation with churn | No gender-specific intervention is needed or justified by the data |

### Strategic Deployment Suggestion

Deploy the **Random Forest model** as a monthly churn-scoring pipeline:

1. Score all active customers by predicted churn probability
2. Segment into risk tiers (e.g. High > 60%, Medium 30–60%, Low < 30%)
3. Route High-risk customers to a retention team for personalised outreach
4. Apply automated incentives (contract upgrade offers, bundle discounts) to Medium-risk customers
5. Track churn rate month-over-month as the key success metric

> Even a **5% reduction in churn rate** across 7,000 customers — assuming an average monthly revenue of ~$65 — translates to roughly **$270,000 in annual revenue preserved**.

---

## 🚀 How to Run

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Place the dataset in the project root
# File: Telco_Customer_Churn_Dataset.csv

# 3. Launch Jupyter
jupyter notebook SaiKet_Customer_Churn.ipynb
```

> Run all cells top to bottom. All outputs — charts, metrics tables, feature importance plots — are generated inline.

---

## 🧰 Technologies Used

| Tool | Purpose |
|---|---|
| **Python 3.11** | Core language |
| **Pandas** | Data loading, cleaning, and transformation |
| **NumPy** | Numerical operations |
| **Matplotlib / Seaborn** | Data visualisation |
| **scikit-learn** | Model training, evaluation, and feature importance |
| **Jupyter Notebook** | Interactive development and presentation |

---

## 📚 What I Learned

- How to diagnose and fix mixed-type columns (`TotalCharges` as string) — a common real-world data quality issue
- Why accuracy is a misleading metric on imbalanced classification problems, and when to prioritise Recall vs Precision based on business cost
- How Random Forest feature importances can validate (and sometimes contradict) EDA findings
- How to connect model outputs directly to business strategy — not just reporting numbers, but recommending actions

---

## 👤 Author

**Mangaliso Maduna**  
Software Engineer & Data Scientist  
MSc Applied Data Sciences — University of Johannesburg  
Microsoft Certified: Azure Data Fundamentals (DP-900) · Azure Fundamentals (AZ-900) · Fabric Analytics Engineer (DP-700)

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?logo=github)](https://github.com/Mangaliso-Maduna)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin)](https://linkedin.com/in/mangalisom)

---

## 📄 License

This project was completed as part of a Data Science Internship at **SaiKet Systems**.  
Dataset sourced from IBM via Kaggle under public use terms.
