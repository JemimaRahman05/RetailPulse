# src/cleaning.py
import pandas as pd
import numpy as np

def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Cancelled invoices
    df["is_cancelled"] = df["Invoice"].astype(str).str.startswith("C")
    # Remove CustomerId which are null
    df = df.dropna(subset=["Customer ID"])
    df["Customer ID"] = df["Customer ID"].astype(int)
    # Remove Negative/zero quantity
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0) & (df["is_cancelled"] == False)]
    #Calculate Revenue
    df["Revenue"] = df["Quantity"] * df["Price"]
    #Changing Invoicedata column
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def build_rfm(df: pd.DataFrame, snapshot_date=None) -> pd.DataFrame:
    #Calculating Recency, Frequency, Monetary
    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("Customer ID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    ).reset_index()

    #5 Types of Score
    rfm["R_score"] = pd.qcut(rfm["Recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["Monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]
    return rfm