# House Price Prediction Project

## Overview
This project implements a machine learning pipeline for predicting house prices based on various features like square footage, number of rooms, location, etc.

## Features
- Complete ML pipeline from data loading to model evaluation
- Multiple model comparison (Linear Regression, Ridge, Lasso, Random Forest, XGBoost)
- Comprehensive EDA with visualizations
- Feature importance analysis using SHAP
- Automated report generation

## Project Structure
```
.
├── house_price_pipeline.py   # Main pipeline implementation
├── config.py                 # Configuration parameters
├── utils.py                  # Utility functions
├── requirements.txt          # Project dependencies
├── README.md                # Project documentation
└── results/                 # Generated plots and reports
```

## Setup
1. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage Guide

### Quick Start
The simplest way to use the pipeline:

```python
from house_price_pipeline import HousePricePipeline

# Create and run pipeline with default settings
pipeline = HousePricePipeline()
pipeline.run_pipeline()
```

### Step-by-Step Usage

1. **Initialize and Load Data**
```python
from house_price_pipeline import HousePricePipeline

# Create pipeline instance
pipeline = HousePricePipeline()

# Load your own data or use synthetic data
pipeline.load_data()  # Uses synthetic data
# OR
pipeline.load_data("path/to/your/data.csv")  # Load your CSV file
```

2. **Run Individual Steps**
```python
# Perform EDA analysis (creates visualizations in results/)
pipeline.eda_analysis()

# Perform feature engineering
pipeline.feature_engineering()

# Train and evaluate models
X = pipeline.data.drop('price', axis=1)
y = pipeline.data['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
pipeline.train_models(X_train, X_test, y_train, y_test)

# Generate report
report = pipeline.generate_report()
print(report)
```

### Example Outputs

After running the pipeline, you'll find:

1. **In the results/ directory:**
   - `eda_price_dist.png` - Price distribution
   - `eda_correlation.png` - Feature correlations
   - `model_comparison.png` - Model performance comparison
   - `shap_rf.png` - Feature importance for Random Forest
   - `report.md` - Complete analysis report

2. **Model Performance Example:**
```
Model       R2 Score    RMSE       MAE
Linear      0.85        50,000     42,000
Ridge       0.86        48,000     40,000
Random F.   0.92        35,000     30,000
XGBoost     0.93        32,000     28,000
```

### Common Use Cases

1. **Using Your Own Dataset**
```python
pipeline = HousePricePipeline()
pipeline.load_data("your_houses.csv")
pipeline.run_pipeline()
```

2. **Getting Model Predictions**
```python
# After running the pipeline
best_model = pipeline.models['xgb']  # or 'rf', 'linear', 'ridge'
predictions = best_model.predict(your_new_data)
```

3. **Accessing Results**
```python
# Get model metrics
print(pipeline.metrics)

# Get feature importance
print(pipeline.feature_importance)
```

### Troubleshooting

Common issues and solutions:

1. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Format Error**
   Ensure your CSV has these columns:
   - sqft_living
   - bedrooms
   - bathrooms
   - price (target variable)
   
3. **Memory Issues**
   Reduce data size:
   ```python
   pipeline.load_data("data.csv")
   pipeline.data = pipeline.data.sample(n=10000)  # Use smaller sample
   ```

### Need Help?

Check the example notebooks in `examples/` or raise an issue on GitHub.

## Results
Check the `results` directory for:
- EDA visualizations
- Model comparison plots
- SHAP analysis plots
- Final report
