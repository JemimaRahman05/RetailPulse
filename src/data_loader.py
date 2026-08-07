import pandas as pd

def load_retail_data(path):
    """
    Retail Dataset Load
    """

    df = pd.read_excel(path)

    return df