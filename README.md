# Cash-on-Delivery Return Prediction in E-Commerce

This project analyzes real-world e-commerce data from a shop operating with a **cash-on-delivery (COD)** business model in West and Central Africa.  
The goal is to understand the drivers behind high return rates and to predict the probability of an order resulting in a return using machine learning.

The project follows a complete **end-to-end data workflow**, covering data analysis, feature engineering, model development, business-oriented reporting, and deployment of a predictive application.

---

## Project Overview

- **Business context:** Cash-on-delivery e-commerce
- **Region:** West & Central Africa
- **Main objective:** Predict the probability of order returns and enable proactive cost-reduction measures
- **Outcome:** Machine learning model and Streamlit application for return risk prediction

---

## Data

- Real e-commerce data from an internal source (private business contact)
- Data includes:
  - Order information
  - Shipping and delivery data
  - Store-related attributes
  - Marketing data (Facebook Ads)
- **Original datasets are confidential and therefore not included in this repository**

The repository focuses on code, structure, and methodology rather than raw data.

---

## Analysis & Methodology

### Exploratory Data Analysis
- Investigation of order, delivery, and return patterns
- Analysis of customer-related effects

### Feature Engineering
- Creation of numerous derived features from raw operational data
- Handling of noisy, incomplete, and unstructured inputs
- Feature selection and transformation for model performance

---

## Machine Learning

- Problem type: **Binary classification** (return vs. successful delivery)
- Trained and evaluated models:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - XGBoost
  - MLPClassifier
- Model evaluation using appropriate classification metrics
- **Random Forest** achieved the best overall performance and was selected for deployment

---

## Streamlit Application

- Interactive Streamlit web app for return prediction
- Users can upload order-related data and receive:
  - Probability of return
  - Classification outcome (return vs. successful delivery)
- Designed to support operational decision-making and cost reduction strategies

---

## SQL & Reporting

- SQL-based data extraction and preprocessing using **Google BigQuery**
- Business-oriented reporting and visualization using **Power BI**
- Dashboards designed to communicate insights clearly to non-technical stakeholders

---

## Project Structure

```

returnprediction-ml-project/
├── python/ # Python scripts and utilities
├── machine_learning/ # EDA, feature engineering, modeling, Streamlit app
├── sql/ # BigQuery SQL queries
├── powerbi/ # Power BI dashboards (.pbix)
├── .gitignore
└── README.md

```


---

## Tech Stack

- **Python** (pandas, numpy, scikit-learn, xgboost, pickle, os, re, fuzzywuzzy)
- **SQL** (Google BigQuery)
- **Power BI**
- **Streamlit**
- **Excel & Power Query**
- **Jupyter Notebook**
- **Visual Studio Code**

---

## Key Learnings

- Working with real, raw, and unstructured business data
- Handling sensitive data responsibly in analytics projects
- Designing end-to-end machine learning pipelines
- Extensive feature engineering for classification problems
- Clear separation of analysis, modeling, and reporting layers
- Applying data science to real operational business challenges
- Practical experience with BigQuery in an analytics workflow

---

## Notes

Due to confidentiality and data protection requirements, original datasets and trained model artifacts are not versioned in this repository.  
All models can be retrained using the provided code structure and methodology.
