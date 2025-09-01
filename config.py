MODEL_PARAMS = {
    'ridge': {
        'alpha': 1.0
    },
    'lasso': {
        'alpha': 1.0
    },
    'random_forest': {
        'n_estimators': 100,
        'random_state': 42
    },
    'xgboost': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'random_state': 42
    }
}

FEATURE_ENGINEERING_PARAMS = {
    'outlier_columns': ['price', 'sqft_living', 'bedrooms', 'bathrooms'],
    'categorical_columns': ['waterfront', 'view', 'condition', 'grade']
}
