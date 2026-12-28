# src/inventory.py
import numpy as np

def recommend_reorder(forecast_demand: float, lead_time_days=7,
                       safety_stock_factor=1.65, demand_std=None):
    
    lead_time_demand = forecast_demand * lead_time_days
    if demand_std is None:
        demand_std = forecast_demand * 0.3  
    safety_stock = safety_stock_factor * demand_std * np.sqrt(lead_time_days)
    reorder_point = lead_time_demand + safety_stock
    return {
        "lead_time_demand": round(lead_time_demand, 1),
        "safety_stock": round(safety_stock, 1),
        "reorder_point": round(reorder_point, 1),
    }