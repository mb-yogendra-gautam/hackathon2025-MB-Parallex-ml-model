"""
Model Training Pipeline for Fitness Center Revenue Prediction
==============================================================

This module trains and evaluates multiple ML models:
1. Linear Regression (Baseline)
2. Random Forest (Recommended)
3. XGBoost (Most Accurate)
4. Prophet (Time Series)

Author: ML Pipeline Team
Date: 2025-11-01
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import joblib
import json

# ML Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# Time series
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    print("Prophet not installed. Time series forecasting will be skipped.")
    PROPHET_AVAILABLE = False

# Import our preprocessing module
from data_preprocessing import FitnessDataPreprocessor, create_sample_data

import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Trains and evaluates multiple ML models for revenue prediction.
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets.
        
        Uses time-based split for time series data.
        
        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target vector
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("\n" + "="*60)
        print("SPLITTING DATA")
        print("="*60)
        
        # For time series, use sequential split (not random)
        split_idx = int(len(X) * (1 - test_size))
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        print(f"Training set: {len(X_train)} samples ({(1-test_size)*100:.0f}%)")
        print(f"Testing set: {len(X_test)} samples ({test_size*100:.0f}%)")
        print(f"\nTraining period: Index {X_train.index[0]} to {X_train.index[-1]}")
        print(f"Testing period: Index {X_test.index[0]} to {X_test.index[-1]}")
        
        return X_train, X_test, y_train, y_test
    
    def calculate_metrics(self, y_true, y_pred, model_name):
        """
        Calculate evaluation metrics for model predictions.
        
        Metrics:
        - MAE (Mean Absolute Error): Average absolute difference
        - RMSE (Root Mean Squared Error): Penalizes large errors
        - R² Score: Proportion of variance explained (0-1, higher is better)
        - MAPE (Mean Absolute Percentage Error): Error as percentage
        - Accuracy (10%): Percentage of predictions within 10% of actual value
        - Accuracy (20%): Percentage of predictions within 20% of actual value
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            model_name (str): Name of the model
            
        Returns:
            dict: Dictionary of metrics
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # MAPE (avoid division by zero)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        
        # Accuracy: Percentage of predictions within threshold
        # For regression, we define accuracy as % within X% of actual value
        within_10_pct = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10)) <= 0.10) * 100
        within_20_pct = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10)) <= 0.20) * 100
        
        metrics = {
            'model': model_name,
            'mae': mae,
            'rmse': rmse,
            'r2_score': r2,
            'mape': mape,
            'accuracy_10pct': within_10_pct,
            'accuracy_20pct': within_20_pct
        }
        
        return metrics
    
    def train_linear_regression(self, X_train, y_train, X_test, y_test):
        """
        Train Linear Regression model (Baseline).
        
        Simple model that assumes linear relationships.
        Fast training, easy to interpret.
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Testing data
            
        Returns:
            tuple: (model, metrics)
        """
        print("\n" + "="*60)
        print("TRAINING LINEAR REGRESSION (Baseline)")
        print("="*60)
        
        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_pred_train, "Linear Regression (Train)")
        test_metrics = self.calculate_metrics(y_test, y_pred_test, "Linear Regression (Test)")
        
        print("\nTraining Metrics:")
        print(f"  MAE:  ${train_metrics['mae']:,.2f}")
        print(f"  RMSE: ${train_metrics['rmse']:,.2f}")
        print(f"  R²:   {train_metrics['r2_score']:.4f}")
        print(f"  MAPE: {train_metrics['mape']:.2f}%")
        print(f"  Accuracy (±10%): {train_metrics['accuracy_10pct']:.2f}%")
        print(f"  Accuracy (±20%): {train_metrics['accuracy_20pct']:.2f}%")
        
        print("\nTesting Metrics:")
        print(f"  MAE:  ${test_metrics['mae']:,.2f}")
        print(f"  RMSE: ${test_metrics['rmse']:,.2f}")
        print(f"  R²:   {test_metrics['r2_score']:.4f}")
        print(f"  MAPE: {test_metrics['mape']:.2f}%")
        print(f"  Accuracy (±10%): {test_metrics['accuracy_10pct']:.2f}%")
        print(f"  Accuracy (±20%): {test_metrics['accuracy_20pct']:.2f}%")
        
        # Feature importance (coefficients)
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'coefficient': model.coef_
        }).sort_values('coefficient', key=abs, ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
        
        return model, test_metrics
    
    def train_random_forest(self, X_train, y_train, X_test, y_test):
        """
        Train Random Forest model (Recommended).
        
        Ensemble of decision trees. Great balance of accuracy and interpretability.
        Handles non-linear relationships well.
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Testing data
            
        Returns:
            tuple: (model, metrics)
        """
        print("\n" + "="*60)
        print("TRAINING RANDOM FOREST (Recommended)")
        print("="*60)
        
        # Initialize model with good default parameters
        model = RandomForestRegressor(
            n_estimators=100,      # Number of trees
            max_depth=15,          # Max tree depth
            min_samples_split=5,   # Min samples to split node
            min_samples_leaf=2,    # Min samples in leaf
            random_state=42,
            n_jobs=-1              # Use all CPU cores
        )
        
        print("Training Random Forest with 100 trees...")
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_pred_train, "Random Forest (Train)")
        test_metrics = self.calculate_metrics(y_test, y_pred_test, "Random Forest (Test)")
        
        print("\nTraining Metrics:")
        print(f"  MAE:  ${train_metrics['mae']:,.2f}")
        print(f"  RMSE: ${train_metrics['rmse']:,.2f}")
        print(f"  R²:   {train_metrics['r2_score']:.4f}")
        print(f"  MAPE: {train_metrics['mape']:.2f}%")
        print(f"  Accuracy (±10%): {train_metrics['accuracy_10pct']:.2f}%")
        print(f"  Accuracy (±20%): {train_metrics['accuracy_20pct']:.2f}%")
        
        print("\nTesting Metrics:")
        print(f"  MAE:  ${test_metrics['mae']:,.2f}")
        print(f"  RMSE: ${test_metrics['rmse']:,.2f}")
        print(f"  R²:   {test_metrics['r2_score']:.4f}")
        print(f"  MAPE: {test_metrics['mape']:.2f}%")
        print(f"  Accuracy (±10%): {test_metrics['accuracy_10pct']:.2f}%")
        print(f"  Accuracy (±20%): {test_metrics['accuracy_20pct']:.2f}%")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
        
        return model, test_metrics
    
    def train_xgboost(self, X_train, y_train, X_test, y_test):
        """
        Train XGBoost model (Most Accurate).
        
        Gradient boosting model. Often the most accurate.
        Handles complex patterns and interactions.
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Testing data
            
        Returns:
            tuple: (model, metrics)
        """
        print("\n" + "="*60)
        print("TRAINING XGBOOST (Most Accurate)")
        print("="*60)
        
        # Initialize model with good default parameters
        model = xgb.XGBRegressor(
            n_estimators=100,       # Number of boosting rounds
            max_depth=6,            # Max tree depth
            learning_rate=0.1,      # Step size shrinkage
            subsample=0.8,          # Subsample ratio
            colsample_bytree=0.8,   # Feature sampling ratio
            random_state=42,
            n_jobs=-1
        )
        
        print("Training XGBoost...")
        # Train without early stopping for compatibility
        model.fit(X_train, y_train, verbose=False)
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_pred_train, "XGBoost (Train)")
        test_metrics = self.calculate_metrics(y_test, y_pred_test, "XGBoost (Test)")
        
        print("\nTraining Metrics:")
        print(f"  MAE:  ${train_metrics['mae']:,.2f}")
        print(f"  RMSE: ${train_metrics['rmse']:,.2f}")
        print(f"  R²:   {train_metrics['r2_score']:.4f}")
        print(f"  MAPE: {train_metrics['mape']:.2f}%")
        print(f"  Accuracy (±10%): {train_metrics['accuracy_10pct']:.2f}%")
        print(f"  Accuracy (±20%): {train_metrics['accuracy_20pct']:.2f}%")
        
        print("\nTesting Metrics:")
        print(f"  MAE:  ${test_metrics['mae']:,.2f}")
        print(f"  RMSE: ${test_metrics['rmse']:,.2f}")
        print(f"  R²:   {test_metrics['r2_score']:.4f}")
        print(f"  MAPE: {test_metrics['mape']:.2f}%")
        print(f"  Accuracy (±10%): {test_metrics['accuracy_10pct']:.2f}%")
        print(f"  Accuracy (±20%): {test_metrics['accuracy_20pct']:.2f}%")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
        
        return model, test_metrics
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """
        Train all models and compare their performance.
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Testing data
            
        Returns:
            dict: Dictionary of all trained models
        """
        print("\n" + "="*80)
        print("TRAINING ALL MODELS")
        print("="*80)
        
        all_metrics = []
        
        # 1. Linear Regression
        lr_model, lr_metrics = self.train_linear_regression(X_train, y_train, X_test, y_test)
        self.models['linear_regression'] = lr_model
        all_metrics.append(lr_metrics)
        
        # 2. Random Forest
        rf_model, rf_metrics = self.train_random_forest(X_train, y_train, X_test, y_test)
        self.models['random_forest'] = rf_model
        all_metrics.append(rf_metrics)
        
        # 3. XGBoost
        xgb_model, xgb_metrics = self.train_xgboost(X_train, y_train, X_test, y_test)
        self.models['xgboost'] = xgb_model
        all_metrics.append(xgb_metrics)
        
        # Compare models
        print("\n" + "="*80)
        print("MODEL COMPARISON (Test Set)")
        print("="*80)
        
        comparison_df = pd.DataFrame(all_metrics)
        print(comparison_df.to_string(index=False))
        
        # Find best model
        best_idx = comparison_df['mape'].idxmin()
        best_full_name = comparison_df.loc[best_idx, 'model']
        
        # Parse model name (handle "Model Name (Test)" format)
        if 'Linear' in best_full_name:
            self.best_model_name = 'linear_regression'
        elif 'Random' in best_full_name:
            self.best_model_name = 'random_forest'
        elif 'XGBoost' in best_full_name or 'XGB' in best_full_name:
            self.best_model_name = 'xgboost'
        
        self.best_model = self.models[self.best_model_name]
        
        print(f"\n🏆 BEST MODEL: {self.best_model_name}")
        print(f"   MAPE: {comparison_df.loc[best_idx, 'mape']:.2f}%")
        print(f"   R² Score: {comparison_df.loc[best_idx, 'r2_score']:.4f}")
        
        return self.models
    
    def plot_predictions(self, y_true, y_pred, model_name, save_path=None):
        """
        Plot actual vs predicted values.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            model_name (str): Name of the model
            save_path (str): Path to save plot
        """
        plt.figure(figsize=(12, 6))
        
        # Plot 1: Actual vs Predicted
        plt.subplot(1, 2, 1)
        plt.scatter(y_true, y_pred, alpha=0.6)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
                 'r--', lw=2, label='Perfect Prediction')
        plt.xlabel('Actual Revenue ($)')
        plt.ylabel('Predicted Revenue ($)')
        plt.title(f'{model_name}\nActual vs Predicted')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Prediction Errors
        plt.subplot(1, 2, 2)
        errors = y_true - y_pred
        plt.hist(errors, bins=20, edgecolor='black', alpha=0.7)
        plt.xlabel('Prediction Error ($)')
        plt.ylabel('Frequency')
        plt.title(f'{model_name}\nPrediction Error Distribution')
        plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.close()
    
    def save_model(self, model_name, filepath):
        """
        Save trained model to disk.
        
        Args:
            model_name (str): Name of the model to save
            filepath (str): Path to save the model
        """
        if model_name not in self.models:
            print(f"Error: Model '{model_name}' not found!")
            return
        
        model = self.models[model_name]
        joblib.dump(model, filepath)
        print(f"\n✅ Model '{model_name}' saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
            
        Returns:
            model: Loaded model
        """
        model = joblib.load(filepath)
        print(f"✅ Model loaded from {filepath}")
        return model


def cross_validate_model(model, X, y, cv=5):
    """
    Perform cross-validation to get more robust performance estimates.
    
    Cross-validation splits data into k folds and trains k models,
    each time using a different fold as test set.
    
    Args:
        model: ML model to validate
        X: Feature matrix
        y: Target vector
        cv (int): Number of folds
        
    Returns:
        dict: Cross-validation scores
    """
    print(f"\nPerforming {cv}-fold cross-validation...")
    
    # Negative MAE because sklearn's cross_val_score maximizes the metric
    mae_scores = -cross_val_score(model, X, y, cv=cv, 
                                   scoring='neg_mean_absolute_error')
    
    r2_scores = cross_val_score(model, X, y, cv=cv, 
                                scoring='r2')
    
    print(f"  MAE: ${mae_scores.mean():,.2f} (± ${mae_scores.std():,.2f})")
    print(f"  R²:  {r2_scores.mean():.4f} (± {r2_scores.std():.4f})")
    
    return {
        'mae_mean': mae_scores.mean(),
        'mae_std': mae_scores.std(),
        'r2_mean': r2_scores.mean(),
        'r2_std': r2_scores.std()
    }


def hyperparameter_tuning(X_train, y_train):
    """
    Perform hyperparameter tuning for Random Forest.
    
    This finds the best combination of parameters for the model.
    Note: This can take a long time!
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        model: Tuned Random Forest model
    """
    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING (Random Forest)")
    print("="*60)
    print("This may take several minutes...")
    
    # Define parameter grid to search
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # Initialize base model
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    
    # Grid search
    grid_search = GridSearchCV(
        rf, param_grid, 
        cv=3,
        scoring='neg_mean_absolute_error',
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print("\nBest Parameters:")
    print(json.dumps(grid_search.best_params_, indent=2))
    print(f"\nBest MAE: ${-grid_search.best_score_:,.2f}")
    
    return grid_search.best_estimator_


if __name__ == "__main__":
    """
    Complete training pipeline example.
    """
    
    print("\n" + "="*80)
    print("FITNESS CENTER REVENUE PREDICTION - MODEL TRAINING")
    print("="*80)
    
    # Step 1: Load and prepare data
    print("\nStep 1: Loading and preparing data...")
    df = create_sample_data()
    
    preprocessor = FitnessDataPreprocessor()
    X, y, feature_names = preprocessor.prepare_features(df)
    
    print(f"\nPrepared {len(X)} samples with {len(feature_names)} features")
    
    # Step 2: Split data
    trainer = ModelTrainer()
    X_train, X_test, y_train, y_test = trainer.split_data(X, y)
    
    # Step 3: Train all models
    models = trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Step 4: Generate prediction plots for all models
    print("\n" + "="*80)
    print("GENERATING PREDICTION PLOTS")
    print("="*80)
    
    for model_name, model in models.items():
        print(f"\nGenerating plot for {model_name}...")
        y_pred = model.predict(X_test)
        trainer.plot_predictions(
            y_test, 
            y_pred, 
            model_name.replace('_', ' ').title(),
            save_path=f'prediction_plot_{model_name}.png'
        )
    
    # Get best model for cross-validation
    best_model = trainer.best_model
    
    # Step 5: Cross-validation on best model
    print("\n" + "="*80)
    print("CROSS-VALIDATION (Best Model)")
    print("="*80)
    cv_results = cross_validate_model(best_model, X, y, cv=5)
    
    # Step 6: Save models
    print("\n" + "="*80)
    print("SAVING MODELS")
    print("="*80)
    
    for model_name in models.keys():
        filepath = f"model_{model_name}.pkl"
        trainer.save_model(model_name, filepath)
    
    # Save preprocessing info
    model_info = {
        'best_model': trainer.best_model_name,
        'feature_names': feature_names,
        'training_date': datetime.now().isoformat(),
        'n_training_samples': len(X_train),
        'n_test_samples': len(X_test),
        'cv_results': cv_results
    }
    
    with open('model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"\nBest Model: {trainer.best_model_name}")
    print(f"Models saved in current directory")
    print(f"Model info saved to: model_info.json")
    print(f"\nPrediction plots saved:")
    for model_name in models.keys():
        print(f"  - prediction_plot_{model_name}.png")
    
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("1. Review model performance metrics")
    print("2. Check prediction_plot_*.png files for visual assessment of each model")
    print("3. Use the trained model for predictions (see prediction_service.py)")
    print("4. Consider retraining with more data as it becomes available")