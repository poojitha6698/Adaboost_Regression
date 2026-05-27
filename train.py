from src.data_loader import load_data
from src.feature_engineering import feature_engineering
from src.data_preprocessing import preprocess_data
from src.model_training import train_model
from src.model_evaluation import evaluate_model


# Load Dataset

df = load_data('ENB2012_data.csv')


# Feature Engineering

df = feature_engineering(df)


# Target Column

target_column = 'Y1'

# Preprocessing

X_train, X_test, y_train, y_test, feature_columns = preprocess_data(
    df,
    target_column
)


# Train Model

model, best_params = train_model(X_train, y_train)


# Prediction

predictions = model.predict(X_test)


# Evaluation

metrics = evaluate_model(y_test, predictions)


print('Best Parameters:')
print(best_params)

print('\nEvaluation Metrics:')
print(metrics)