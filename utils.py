import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os
import matplotlib.pyplot as plt

def create_synthetic_data(n_samples=1000):
    """Create synthetic dataset for house prices"""
    np.random.seed(42)
    
    data = {
        'sqft_living': np.random.normal(2000, 500, n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.randint(1, 4, n_samples),
        'floors': np.random.randint(1, 4, n_samples),
        'waterfront': np.random.binomial(1, 0.1, n_samples),
        'view': np.random.randint(0, 5, n_samples),
        'condition': np.random.randint(1, 6, n_samples),
        'grade': np.random.randint(1, 14, n_samples),
        'yr_built': np.random.randint(1950, 2024, n_samples),
        'lat': np.random.uniform(47.4, 47.8, n_samples),
        'long': np.random.uniform(-122.4, -122.1, n_samples)
    }
    
    # Generate price based on features
    price = (
        200 * data['sqft_living'] +
        50000 * data['bedrooms'] +
        75000 * data['bathrooms'] +
        100000 * data['waterfront'] +
        25000 * data['view'] +
        30000 * data['condition'] +
        40000 * data['grade'] +
        np.random.normal(0, 50000, n_samples)
    )
    
    data['price'] = price
    return pd.DataFrame(data)

def calculate_metrics(model, X_train, X_test, y_train, y_test):
    """Calculate model performance metrics"""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    return {
        'r2_train': r2_score(y_train, y_train_pred),
        'r2_test': r2_score(y_test, y_test_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'mae': mean_absolute_error(y_test, y_test_pred)
    }

def save_plot(fig, filename):
    """Save plot to results directory with proper handling of different plot types"""
    os.makedirs('results', exist_ok=True)
    filepath = os.path.join('results', filename)
    
    if isinstance(fig, plt.Figure):
        fig.savefig(filepath, bbox_inches='tight', dpi=300)
    else:  # If it's an axes object
        fig.figure.savefig(filepath, bbox_inches='tight', dpi=300)
    plt.close()
