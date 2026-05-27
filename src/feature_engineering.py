import pandas as pd


def feature_engineering(df):

    # Example Feature Engineering
    if 'X1' in df.columns and 'X2' in df.columns:
        df['X1_X2_Product'] = df['X1'] * df['X2']

    if 'X3' in df.columns and 'X4' in df.columns:
        df['X3_X4_Sum'] = df['X3'] + df['X4']

    return df