import pandas as pd
from prophet import Prophet

def build_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby(df["InvoiceDate"].dt.date)["Revenue"].sum().reset_index()
    daily.columns = ["ds", "y"]
    daily["ds"] = pd.to_datetime(daily["ds"])
    return daily

def train_prophet(daily_sales: pd.DataFrame, periods=30):
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
    )
    model.add_country_holidays(country_name="UK")
    model.fit(daily_sales)

    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return model, forecast

def mape(y_true, y_pred):
    import numpy as np
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100