from typing import Optional, Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import create_synthetic_data, calculate_metrics, save_plot
from config import MODEL_PARAMS, FEATURE_ENGINEERING_PARAMS

class HousePricePipeline:
    def __init__(self):
        self.data = None
        self.models = {}
        self.metrics = {}
        self.feature_importance = {}
        self.scaler = StandardScaler()
        
    def load_data(self, data_path: Optional[str] = None) -> None:
        """Load data from file or generate synthetic data"""
        if data_path:
            self.data = pd.read_csv(data_path)
        else:
            self.data = create_synthetic_data()
            
    def eda_analysis(self) -> None:
        """Perform exploratory data analysis"""
        # Create results directory if it doesn't exist
        os.makedirs('results', exist_ok=True)
        
        # Price distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(data=self.data, x='price', kde=True, ax=ax)
        ax.set_title('House Price Distribution')
        ax.set_xlabel('Price ($)')
        ax.set_ylabel('Count')
        save_plot(fig, 'eda_price_dist.png')
        
        # Correlation heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(self.data.corr(), annot=True, cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Feature Correlation Matrix')
        save_plot(fig, 'eda_correlation.png')
        
        # Price vs Square Footage
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=self.data, x='sqft_living', y='price', ax=ax)
        ax.set_title('Price vs Living Space')
        ax.set_xlabel('Square Footage')
        ax.set_ylabel('Price ($)')
        save_plot(fig, 'eda_price_vs_sqft.png')
        
        # Price boxplot
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.boxplot(data=self.data, y='price', ax=ax)
        ax.set_title('Price Distribution Boxplot')
        ax.set_ylabel('Price ($)')
        save_plot(fig, 'eda_price_boxplot.png')
        
        # Price by bedrooms
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=self.data, x='bedrooms', y='price', ax=ax)
        ax.set_title('Price Distribution by Number of Bedrooms')
        ax.set_xlabel('Number of Bedrooms')
        ax.set_ylabel('Price ($)')
        save_plot(fig, 'eda_price_by_bedrooms.png')
        
        plt.close('all')  # Close any remaining figures
        
    def feature_engineering(self) -> None:
        """Perform feature engineering"""
        # Create new features
        self.data['house_age'] = 2024 - self.data['yr_built']
        self.data['price_per_sqft'] = self.data['price'] / self.data['sqft_living']
        self.data['total_rooms'] = self.data['bedrooms'] + self.data['bathrooms']
        self.data['luxury_score'] = self.data['grade'] * self.data['condition']
        
        # Handle outliers using IQR
        for col in FEATURE_ENGINEERING_PARAMS['outlier_columns']:
            q1 = self.data[col].quantile(0.25)
            q3 = self.data[col].quantile(0.75)
            iqr = q3 - q1
            self.data = self.data[
                (self.data[col] >= q1 - 1.5 * iqr) & 
                (self.data[col] <= q3 + 1.5 * iqr)
            ]
            
    def train_models(self, X_train, X_test, y_train, y_test) -> None:
        """Train and evaluate models"""
        model_classes = {
            'linear': LinearRegression(),
            'ridge': Ridge(**MODEL_PARAMS['ridge']),
            'lasso': Lasso(**MODEL_PARAMS['lasso']),
            'rf': RandomForestRegressor(**MODEL_PARAMS['random_forest']),
            'xgb': xgb.XGBRegressor(**MODEL_PARAMS['xgboost'])
        }
        
        for name, model in model_classes.items():
            model.fit(X_train, y_train)
            self.models[name] = model
            self.metrics[name] = calculate_metrics(model, X_train, X_test, y_train, y_test)
            
    def model_comparison(self) -> None:
        """Compare model performances"""
        metrics_df = pd.DataFrame(self.metrics).round(3)
        plt.figure(figsize=(10, 6))
        metrics_df.plot(kind='bar')
        save_plot(plt, 'model_comparison.png')
        
    def feature_importance_analysis(self) -> None:
        """Analyze feature importance using SHAP"""
        for name, model in self.models.items():
            if name in ['rf', 'xgb']:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
                shap.summary_plot(shap_values, X_test, show=False)
                save_plot(plt, f'shap_{name}.png')
                
    def generate_report(self) -> str:
        """Generate final report with results"""
        report = [
            "# House Price Prediction Report\n",
            "## Model Performance\n",
            pd.DataFrame(self.metrics).round(3).to_markdown(),
            "\n## Feature Importance\n",
            "See SHAP plots in the results directory\n"
        ]
        return "\n".join(report)
        
    def run_pipeline(self) -> None:
        """Run complete pipeline"""
        self.load_data()
        self.eda_analysis()
        self.feature_engineering()
        
        # Split data
        X = self.data.drop('price', axis=1)
        y = self.data['price']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.train_models(X_train_scaled, X_test_scaled, y_train, y_test)
        self.model_comparison()
        self.feature_importance_analysis()
        report = self.generate_report()
        
        with open('results/report.md', 'w') as f:
            f.write(report)
        report = self.generate_report()
        
        with open('results/report.md', 'w') as f:
            f.write(report)
