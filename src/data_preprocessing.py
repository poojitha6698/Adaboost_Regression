from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


def preprocess_data(df, target_column):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    os.makedirs('saved_models', exist_ok=True)
    joblib.dump(scaler, 'saved_models/scaler.pkl')
    joblib.dump(X.columns.tolist(), 'saved_models/feature_columns.pkl')

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test, X.columns