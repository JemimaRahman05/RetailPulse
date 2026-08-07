
print("Pipeline Started")
from data_loader import load_retail_data
from cleaning import clean_transactions, build_rfm
from segmentation import segment_customers
from churn import build_churn_labels, train_churn_model
from forecasting import build_daily_sales, train_prophet
import joblib

def run_pipeline():
    print("1.Data Loading")
    df = load_retail_data("data/processed/online_retail_II.xlsx")

    print("2.Data Cleaninng")
    df = clean_transactions(df)
    rfm = build_rfm(df)

    print("3.Data Segmentation")
    rfm, kmeans, scaler = segment_customers(rfm)

    print("4. Churn model training")
    rfm = build_churn_labels(rfm)
    churn_model, explainer, shap_values, X_test = train_churn_model(rfm)

    print("5.Forcasting")
    daily = build_daily_sales(df)
    prophet_model, forecast = train_prophet(daily)

    print("Save the result")
    rfm.to_csv("data/processed/rfm_segmented.csv", index=False)
    forecast.to_csv("data/processed/forecast.csv", index=False)
    joblib.dump(churn_model, "models/churn_model.pkl")
    joblib.dump(kmeans, "models/kmeans.pkl")
    print("model trained successfully")

if __name__ == "__main__":
    run_pipeline()