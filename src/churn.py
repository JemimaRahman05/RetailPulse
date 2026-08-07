import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import shap

def build_churn_labels(rfm: pd.DataFrame, churn_days=90):
    rfm = rfm.copy()
    rfm["Churned"] = (rfm["Recency"] > churn_days).astype(int)
    return rfm

def train_churn_model(rfm: pd.DataFrame):
    features = ["Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score"]
    X = rfm[features]
    y = rfm["Churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        eval_metric="auc", random_state=42
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"AUC-ROC: {auc:.3f}")
    print(classification_report(y_test, model.predict(X_test)))

    # SHAP explainability
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    return model, explainer, shap_values, X_test