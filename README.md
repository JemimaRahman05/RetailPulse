# RetailPulse - AI Powered Retail Analytics System

## Project Overview

RetailPulse is an AI-powered retail analytics platform designed to help retail businesses analyze customer behavior, forecast product demand, identify customers at risk of churn, and optimize inventory management.

The project includes:

- Demand Forecasting using Prophet
- Customer Segmentation using RFM Analysis and K-Means Clustering
- Customer Churn Prediction using XGBoost
- Inventory Reorder Recommendation
- Interactive Streamlit Dashboard
- Data Drift Monitoring using Evidently AI
- ML Experiment Tracking using MLflow

---

# Project Structure

```text
RetailPulse/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── processed/
│       ├── online_retail_II.xlsx
│       ├── forecast.csv
│       └── rfm_segmented.csv
│
├── models/
│   ├── churn_model.pkl
│   └── kmeans.pkl
│
├── reports/
│   ├── drift_report.html
│   ├── forecast_plot.png
│   └── app.log
│
├── src/
│   ├── data_loader.py
│   ├── cleaning.py
│   ├── segmentation.py
│   ├── forecasting.py
│   ├── churn.py
│   ├── inventory.py
│   ├── monitoring.py
│   ├── monitoring_simple.py
│   └── pipeline.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Features

## Demand Forecasting

- Sales forecasting using Prophet
- Forecast visualization
- Promotional demand simulation

## Customer Segmentation

- RFM Analysis
- K-Means clustering
- Interactive 3D visualization

## Customer Churn Prediction

- XGBoost classification model
- SHAP-based model explainability
- High-risk customer identification

## Inventory Recommendation

- Safety stock calculation
- Reorder point recommendation

## Monitoring

- Data Drift Detection using Evidently AI
- MLflow experiment tracking

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Prophet
- XGBoost
- SHAP
- Streamlit
- Plotly
- MLflow
- Evidently AI
- Joblib

---

# Installation

Clone the repository:

```bash
git clone https://github.com/JemimaRahman05/RetailPulse
cd RetailPulse
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

# Live Demo

The deployed Streamlit dashboard is available at:

https://retailpulse-hydpz6tl7estwxad5ybdrq.streamlit.app/

---

# Running the Project

Generate processed data and trained models:

```bash
python src/pipeline.py
```

Launch the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

The application will be available at:

```
http://localhost:8501/
```

---

# Model Performance

| Model | Performance |
|--------|-------------|
| Customer Segmentation | Silhouette Score: 0.459 |
| Customer Churn Prediction | See the note under Results |
| Demand Forecasting | Prophet Time Series Model |

---

# Dashboard Modules

- Demand Forecast
- Customer Segmentation
- Churn Prediction
- Inventory Recommendation

---

# Output Files

After running the pipeline, the following files are generated:

```
data/processed/rfm_segmented.csv
data/processed/forecast.csv
models/churn_model.pkl
models/kmeans.pkl
reports/drift_report.html
reports/forecast_plot.png
```

---

## Results

### Customer Segmentation

- Algorithm: K-Means
- Number of clusters: 6
- Silhouette Score: 0.459

### Churn Prediction

- Model: XGBoost
- Note: customers are labelled as churned when their last purchase was more than 90 days ago, and `Recency` is also a model input. The near-perfect scores therefore come from label leakage and do not measure real predictive power. A fair evaluation would predict churn from an earlier time window.

---

# Future Improvements

- Real-time demand forecasting
- REST API integration
- Cloud deployment
- Automated model retraining
- Email notification system

---

# Author

Jemima Rahman Appi

AI & Data Science Project