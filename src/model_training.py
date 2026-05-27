from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV
import joblib
import os



def train_model(X_train, y_train):

    base_model = DecisionTreeRegressor(random_state=42)

    adaboost = AdaBoostRegressor(
        estimator=base_model,
        random_state=42
    )

    param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 1.0],
        'loss': ['linear', 'square', 'exponential'],
        'estimator__max_depth': [2, 3, 5]
    }

    grid_search = GridSearchCV(
        estimator=adaboost,
        param_grid=param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=2
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    os.makedirs('saved_models', exist_ok=True)
    joblib.dump(best_model, 'saved_models/adaboost_model.pkl')

    return best_model, grid_search.best_params_