"""
Production API Endpoint for Fitness Center Revenue Prediction
==============================================================

A FastAPI-based REST API for making revenue predictions.

Run: uvicorn api_server:app --reload
Or: python api_server.py

Author: ML Pipeline Team
Date: 2025-11-01
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from enum import Enum
import joblib
import json
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import os
import uuid

# Load all trained models
models = {}
model_files = {
    'linear_regression': 'model_linear_regression.pkl',
    'random_forest': 'model_random_forest.pkl',
    'xgboost': 'model_xgboost.pkl'
}

try:
    for model_name, filename in model_files.items():
        try:
            models[model_name] = joblib.load(filename)
            print(f"✅ {model_name} loaded successfully!")
        except Exception as e:
            print(f"⚠️ Warning: Could not load {model_name}: {e}")
    
    with open('model_info.json', 'r') as f:
        model_info = json.load(f)
    
    if not models:
        raise Exception("No models were loaded successfully")
        
    print(f"\n✅ Total models loaded: {len(models)}")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    models = {}
    model_info = {}

# Set default model
default_model_name = model_info.get('best_model', 'linear_regression')

# Initialize FastAPI app
app = FastAPI(
    title="Fitness Center Revenue Predictor API",
    description="ML-powered revenue prediction for fitness centers",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Data Models
# ============================================================================

class PredictionInput(BaseModel):
    # Core business metrics
    member_count: int = Field(..., ge=0, description="Number of active members")
    staff_count: int = Field(..., ge=1, description="Number of staff members")
    trainer_count: int = Field(..., ge=1, description="Number of personal trainers")
    marketing_spend: float = Field(..., ge=0, description="Daily marketing spend")
    class_count: int = Field(..., ge=0, description="Number of classes offered per day")
    daily_visitors: int = Field(..., ge=0, description="Number of daily visitors")
    
    # Revenue streams
    membership_revenue: Optional[float] = Field(0, ge=0, description="Membership revenue")
    class_revenue: Optional[float] = Field(0, ge=0, description="Class revenue")
    pt_revenue: Optional[float] = Field(0, ge=0, description="Personal training revenue")
    retail_revenue: Optional[float] = Field(0, ge=0, description="Retail revenue")
    spa_revenue: Optional[float] = Field(0, ge=0, description="Spa/wellness revenue")
    juice_bar_revenue: Optional[float] = Field(0, ge=0, description="Juice bar revenue")
    dropin_revenue: Optional[float] = Field(0, ge=0, description="Drop-in revenue")
    
    # Member dynamics
    new_members: Optional[int] = Field(0, ge=0, description="New member signups")
    churned_members: Optional[int] = Field(0, ge=0, description="Members who left")
    
    # Date features
    month: int = Field(..., ge=1, le=12, description="Month (1-12)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    is_weekend: Optional[int] = Field(0, ge=0, le=1, description="1 if weekend, 0 otherwise")
    is_monday: Optional[int] = Field(0, ge=0, le=1, description="1 if Monday, 0 otherwise")
    is_holiday_season: Optional[int] = Field(0, ge=0, le=1, description="1 if Nov-Dec, 0 otherwise")
    is_new_year: Optional[int] = Field(0, ge=0, le=1, description="1 if Jan-Feb, 0 otherwise")
    is_summer: Optional[int] = Field(0, ge=0, le=1, description="1 if Jun-Aug, 0 otherwise")
    
    # Lag features (historical values)
    total_revenue_lag_1: Optional[float] = Field(0, description="Total revenue 1 day ago")
    total_revenue_lag_7: Optional[float] = Field(0, description="Total revenue 7 days ago")
    total_revenue_lag_14: Optional[float] = Field(0, description="Total revenue 14 days ago")
    
    member_count_lag_1: Optional[int] = Field(0, description="Member count 1 day ago")
    member_count_lag_7: Optional[int] = Field(0, description="Member count 7 days ago")
    member_count_lag_14: Optional[int] = Field(0, description="Member count 14 days ago")
    
    daily_visitors_lag_1: Optional[int] = Field(0, description="Daily visitors 1 day ago")
    daily_visitors_lag_7: Optional[int] = Field(0, description="Daily visitors 7 days ago")
    daily_visitors_lag_14: Optional[int] = Field(0, description="Daily visitors 14 days ago")
    
    marketing_spend_lag_1: Optional[float] = Field(0, description="Marketing spend 1 day ago")
    marketing_spend_lag_7: Optional[float] = Field(0, description="Marketing spend 7 days ago")
    marketing_spend_lag_14: Optional[float] = Field(0, description="Marketing spend 14 days ago")
    
    class_revenue_lag_1: Optional[float] = Field(0, description="Class revenue 1 day ago")
    class_revenue_lag_7: Optional[float] = Field(0, description="Class revenue 7 days ago")
    class_revenue_lag_14: Optional[float] = Field(0, description="Class revenue 14 days ago")
    
    pt_revenue_lag_1: Optional[float] = Field(0, description="PT revenue 1 day ago")
    pt_revenue_lag_7: Optional[float] = Field(0, description="PT revenue 7 days ago")
    pt_revenue_lag_14: Optional[float] = Field(0, description="PT revenue 14 days ago")
    
    # Rolling features (7-day averages)
    total_revenue_rolling_mean_7: Optional[float] = Field(0, description="7-day avg revenue")
    total_revenue_rolling_std_7: Optional[float] = Field(0, description="7-day revenue std dev")
    member_count_rolling_mean_7: Optional[int] = Field(0, description="7-day avg members")
    member_count_rolling_std_7: Optional[float] = Field(0, description="7-day member std dev")
    daily_visitors_rolling_mean_7: Optional[int] = Field(0, description="7-day avg visitors")
    daily_visitors_rolling_std_7: Optional[float] = Field(0, description="7-day visitor std dev")
    
    # Rolling features (14-day averages)
    total_revenue_rolling_mean_14: Optional[float] = Field(0, description="14-day avg revenue")
    total_revenue_rolling_std_14: Optional[float] = Field(0, description="14-day revenue std dev")
    member_count_rolling_mean_14: Optional[int] = Field(0, description="14-day avg members")
    member_count_rolling_std_14: Optional[float] = Field(0, description="14-day member std dev")
    daily_visitors_rolling_mean_14: Optional[int] = Field(0, description="14-day avg visitors")
    daily_visitors_rolling_std_14: Optional[float] = Field(0, description="14-day visitor std dev")
    
    # Rolling features (30-day averages)
    total_revenue_rolling_mean_30: Optional[float] = Field(0, description="30-day avg revenue")
    total_revenue_rolling_std_30: Optional[float] = Field(0, description="30-day revenue std dev")
    member_count_rolling_mean_30: Optional[int] = Field(0, description="30-day avg members")
    member_count_rolling_std_30: Optional[float] = Field(0, description="30-day member std dev")
    daily_visitors_rolling_mean_30: Optional[int] = Field(0, description="30-day avg visitors")
    daily_visitors_rolling_std_30: Optional[float] = Field(0, description="30-day visitor std dev")
    
    class Config:
        schema_extra = {
            "example": {
                "member_count": 300,
                "staff_count": 12,
                "trainer_count": 8,
                "marketing_spend": 150,
                "class_count": 8,
                "daily_visitors": 105,
                "membership_revenue": 9500,
                "class_revenue": 1575,
                "pt_revenue": 4200,
                "retail_revenue": 470,
                "month": 3,
                "day_of_week": 2,
                "total_revenue_lag_1": 5200,
                "total_revenue_lag_7": 5100,
                "member_count_lag_1": 298,
                "daily_visitors_lag_1": 103,
                "total_revenue_rolling_mean_7": 5150,
                "member_count_rolling_mean_7": 298
            }
        }


class ScenarioInput(BaseModel):
    base_data: PredictionInput
    changes: Dict[str, float]


def prepare_features(data: Dict) -> pd.DataFrame:
    """
    Prepare features for prediction - matches training pipeline.
    Creates all derived features including interactions, date encodings, and rate of change.
    """
    features = data.copy()
    
    # ========== DATE FEATURES ==========
    month = features.get('month', 1)
    day_of_week = features.get('day_of_week', 0)
    
    # Cyclical encoding for month
    features['month_sin'] = np.sin(2 * np.pi * month / 12)
    features['month_cos'] = np.cos(2 * np.pi * month / 12)
    
    # Quarter (Q1-Q4)
    features['quarter'] = (month - 1) // 3 + 1
    
    # Year indicator (use current year as baseline, adjust if needed)
    features['year'] = features.get('year', 2025)
    
    # Year/Quarter start indicators
    features['is_year_start'] = 1 if month == 1 else 0
    features['is_quarter_start'] = 1 if month in [1, 4, 7, 10] else 0
    
    # ========== INTERACTION FEATURES ==========
    
    # Revenue per member
    if 'total_revenue_lag_1' in features and 'member_count' in features:
        features['revenue_per_member'] = features['total_revenue_lag_1'] / (features['member_count'] + 1)
    
    # Revenue per visitor
    if 'total_revenue_lag_1' in features and 'daily_visitors' in features:
        features['revenue_per_visitor'] = features['total_revenue_lag_1'] / (features['daily_visitors'] + 1)
    
    # Marketing efficiency
    if 'new_members' in features and 'marketing_spend' in features:
        features['marketing_efficiency'] = features['new_members'] / (features['marketing_spend'] + 1)
    
    # Staffing ratios
    if 'member_count' in features and 'staff_count' in features:
        features['members_per_staff'] = features['member_count'] / (features['staff_count'] + 1)
    
    if 'daily_visitors' in features and 'staff_count' in features:
        features['visitors_per_staff'] = features['daily_visitors'] / (features['staff_count'] + 1)
    
    # Class utilization
    if 'member_count' in features and 'class_count' in features:
        features['members_per_class'] = features['member_count'] / (features['class_count'] + 1)
    
    # Churn rate
    if 'churned_members' in features and 'member_count' in features:
        features['churn_rate'] = features['churned_members'] / (features['member_count'] + 1)
    
    # Product mix ratios
    total_rev_lag = features.get('total_revenue_lag_1', 1)
    if total_rev_lag > 0:
        if 'membership_revenue' in features:
            features['membership_revenue_ratio'] = features['membership_revenue'] / (total_rev_lag + 1)
        if 'class_revenue' in features:
            features['class_revenue_ratio'] = features['class_revenue'] / (total_rev_lag + 1)
        if 'pt_revenue' in features:
            features['pt_revenue_ratio'] = features['pt_revenue'] / (total_rev_lag + 1)
        if 'retail_revenue' in features:
            features['retail_revenue_ratio'] = features['retail_revenue'] / (total_rev_lag + 1)
    
    # Trainer productivity
    if 'pt_revenue' in features and 'trainer_count' in features:
        features['pt_revenue_per_trainer'] = features['pt_revenue'] / (features['trainer_count'] + 1)
    
    # Visitor conversion
    if 'member_count' in features and 'daily_visitors' in features:
        features['member_to_visitor_ratio'] = features['member_count'] / (features['daily_visitors'] + 1)
    
    # ========== RATE OF CHANGE FEATURES ==========
    # Calculate rate of change from lag-1 to current
    
    if 'total_revenue_lag_1' in features and 'total_revenue_lag_7' in features:
        if features['total_revenue_lag_7'] > 0:
            features['total_revenue_rate_of_change'] = (
                (features['total_revenue_lag_1'] - features['total_revenue_lag_7']) / 
                features['total_revenue_lag_7']
            )
        else:
            features['total_revenue_rate_of_change'] = 0
    
    if 'member_count_lag_1' in features and 'member_count_lag_7' in features:
        if features['member_count_lag_7'] > 0:
            features['member_count_rate_of_change'] = (
                (features['member_count_lag_1'] - features['member_count_lag_7']) / 
                features['member_count_lag_7']
            )
        else:
            features['member_count_rate_of_change'] = 0
    
    if 'daily_visitors_lag_1' in features and 'daily_visitors_lag_7' in features:
        if features['daily_visitors_lag_7'] > 0:
            features['daily_visitors_rate_of_change'] = (
                (features['daily_visitors_lag_1'] - features['daily_visitors_lag_7']) / 
                features['daily_visitors_lag_7']
            )
        else:
            features['daily_visitors_rate_of_change'] = 0
    
    if 'staff_count' in features and 'member_count_lag_7' in features:
        # Approximate staff rate of change (assuming relatively stable)
        features['staff_count_rate_of_change'] = 0.0
    
    # ========== ROLLING FEATURES FOR OTHER REVENUE STREAMS ==========
    # Add rolling features for membership, class, and PT revenue if not already present
    
    # Membership revenue rolling features
    for window in [7, 14, 30]:
        mean_col = f'membership_revenue_rolling_mean_{window}'
        std_col = f'membership_revenue_rolling_std_{window}'
        if mean_col not in features:
            # Use a fraction of total revenue rolling mean as approximation
            total_mean = features.get(f'total_revenue_rolling_mean_{window}', 0)
            features[mean_col] = total_mean * 0.50  # Assume ~50% from membership
        if std_col not in features:
            total_std = features.get(f'total_revenue_rolling_std_{window}', 0)
            features[std_col] = total_std * 0.50
    
    # Class revenue rolling features
    for window in [7, 14, 30]:
        mean_col = f'class_revenue_rolling_mean_{window}'
        std_col = f'class_revenue_rolling_std_{window}'
        if mean_col not in features:
            total_mean = features.get(f'total_revenue_rolling_mean_{window}', 0)
            features[mean_col] = total_mean * 0.25  # Assume ~25% from classes
        if std_col not in features:
            total_std = features.get(f'total_revenue_rolling_std_{window}', 0)
            features[std_col] = total_std * 0.25
    
    # PT revenue rolling features
    for window in [7, 14, 30]:
        mean_col = f'pt_revenue_rolling_mean_{window}'
        std_col = f'pt_revenue_rolling_std_{window}'
        if mean_col not in features:
            total_mean = features.get(f'total_revenue_rolling_mean_{window}', 0)
            features[mean_col] = total_mean * 0.20  # Assume ~20% from PT
        if std_col not in features:
            total_std = features.get(f'total_revenue_rolling_std_{window}', 0)
            features[std_col] = total_std * 0.20
    
    # Create DataFrame with all features
    df = pd.DataFrame([features])
    
    # Ensure all required features from training are present
    for feature in model_info.get('feature_names', []):
        if feature not in df.columns:
            df[feature] = 0  # Default value for missing features
    
    # Select only the features used in training (in correct order)
    if model_info.get('feature_names'):
        df = df[model_info['feature_names']]
    
    return df


def generate_prediction_plot(prediction: float, model_name: str, confidence_interval: Dict, 
                              input_data: Dict, plot_id: str):
    """
    Generate a visualization for a single prediction.
    
    Args:
        prediction: The predicted revenue value
        model_name: Name of the model used
        confidence_interval: Dict with 'lower' and 'upper' bounds
        input_data: The input features used for prediction
        plot_id: Unique identifier for the plot
    
    Returns:
        str: Path where the plot was saved
    """
    # Create predictions directory if it doesn't exist
    os.makedirs("predictions", exist_ok=True)
    
    save_path = os.path.join("predictions", f"{plot_id}.png")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Prediction with confidence interval
    ax1.barh(['Prediction'], [prediction], color='#2E86AB', alpha=0.8)
    ax1.errorbar([prediction], ['Prediction'], 
                 xerr=[[prediction - confidence_interval['lower']], 
                       [confidence_interval['upper'] - prediction]],
                 fmt='none', ecolor='red', capsize=5, capthick=2, label='95% Confidence Interval')
    ax1.set_xlabel('Revenue ($)', fontsize=12)
    ax1.set_title(f'{model_name.replace("_", " ").title()}\nPredicted Revenue', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='x')
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    # Plot 2: Key input features
    key_features = ['member_count', 'staff_count', 'marketing_spend', 'class_count']
    feature_values = [input_data.get(feat, 0) for feat in key_features]
    feature_labels = [feat.replace('_', ' ').title() for feat in key_features]
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    ax2.bar(feature_labels, feature_values, color=colors, alpha=0.8)
    ax2.set_ylabel('Value', fontsize=12)
    ax2.set_title('Key Input Features', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.tick_params(axis='x', rotation=45)
    
    # Format y-axis for large numbers
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, p: f'{y:,.0f}'))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Plot saved: {save_path}")
    
    return save_path


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    return {
        "name": "Fitness Center Revenue Predictor",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")
    return {
        "status": "healthy", 
        "models_loaded": len(models),
        "available_models": list(models.keys())
    }


@app.get("/model-info")
async def get_model_info():
    return {
        "default_model": default_model_name,
        "available_models": list(models.keys()),
        "training_date": model_info.get('training_date', 'Unknown'),
        "n_features": len(model_info.get('feature_names', [])),
        "feature_names": model_info.get('feature_names', [])
    }


@app.get("/models")
async def list_models():
    """List all available models"""
    return {
        "models": list(models.keys()),
        "default_model": default_model_name,
        "total_models": len(models)
    }


@app.post("/predict")
async def predict_revenue(
    input_data: PredictionInput,
    model_name: Optional[str] = Query(None, description="Model to use (linear_regression, random_forest, xgboost)"),
    generate_plot: bool = Query(True, description="Generate prediction plot")
):
    """Make a revenue prediction with a specific model"""
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")
    
    # Use default model if not specified
    selected_model_name = model_name or default_model_name
    
    # Validate model name
    if selected_model_name not in models:
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{selected_model_name}' not found. Available models: {list(models.keys())}"
        )
    
    selected_model = models[selected_model_name]
    
    try:
        X = prepare_features(input_data.dict())
        prediction = selected_model.predict(X)[0]
        
        confidence_interval = {
            "lower": float(prediction * 0.95),
            "upper": float(prediction * 1.05)
        }
        
        response = {
            "predicted_revenue": float(prediction),
            "confidence_interval": confidence_interval,
            "timestamp": datetime.now().isoformat(),
            "model": selected_model_name
        }
        
        # Generate plot if requested
        if generate_plot:
            # Generate unique plot ID
            plot_id = str(uuid.uuid4())
            
            generate_prediction_plot(
                prediction=float(prediction),
                model_name=selected_model_name,
                confidence_interval=confidence_interval,
                input_data=input_data.dict(),
                plot_id=plot_id
            )
            
            response["plot_id"] = plot_id
        
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/scenario")
async def analyze_scenario(
    input_data: ScenarioInput,
    model_name: Optional[str] = Query(None, description="Model to use (linear_regression, random_forest, xgboost)")
):
    """Analyze a what-if scenario with a specific model"""
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")
    
    # Use default model if not specified
    selected_model_name = model_name or default_model_name
    
    # Validate model name
    if selected_model_name not in models:
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{selected_model_name}' not found. Available models: {list(models.keys())}"
        )
    
    selected_model = models[selected_model_name]
    
    try:
        # Baseline prediction
        baseline_X = prepare_features(input_data.base_data.dict())
        baseline_pred = selected_model.predict(baseline_X)[0]
        
        # Scenario prediction
        scenario_data = input_data.base_data.dict()
        for key, change in input_data.changes.items():
            if key in scenario_data:
                scenario_data[key] += change
        
        scenario_X = prepare_features(scenario_data)
        scenario_pred = selected_model.predict(scenario_X)[0]
        
        # Calculate impact
        revenue_change = scenario_pred - baseline_pred
        revenue_change_pct = (revenue_change / baseline_pred * 100) if baseline_pred > 0 else 0
        
        return {
            "baseline_revenue": float(baseline_pred),
            "scenario_revenue": float(scenario_pred),
            "impact": {
                "revenue_change": float(revenue_change),
                "percentage_change": float(revenue_change_pct)
            },
            "changes": input_data.changes,
            "model": selected_model_name
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-all")
async def predict_revenue_all_models(input_data: PredictionInput):
    """Make revenue predictions using all available models"""
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")
    
    try:
        X = prepare_features(input_data.dict())
        predictions = {}
        
        for model_name, model in models.items():
            prediction = model.predict(X)[0]
            predictions[model_name] = {
                "predicted_revenue": float(prediction),
                "confidence_interval": {
                    "lower": float(prediction * 0.95),
                    "upper": float(prediction * 1.05)
                }
            }
        
        # Calculate statistics across models
        all_predictions = [pred["predicted_revenue"] for pred in predictions.values()]
        mean_prediction = np.mean(all_predictions)
        std_prediction = np.std(all_predictions)
        min_prediction = np.min(all_predictions)
        max_prediction = np.max(all_predictions)
        
        return {
            "predictions": predictions,
            "statistics": {
                "mean": float(mean_prediction),
                "std": float(std_prediction),
                "min": float(min_prediction),
                "max": float(max_prediction),
                "range": float(max_prediction - min_prediction)
            },
            "default_model": default_model_name,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/plot/{plot_id}")
async def get_prediction_plot(plot_id: str):
    """Retrieve a generated prediction plot by ID"""
    plot_path = os.path.join("predictions", f"{plot_id}.png")
    
    if not os.path.exists(plot_path):
        raise HTTPException(status_code=404, detail=f"Plot with ID '{plot_id}' not found")
    
    return FileResponse(
        plot_path,
        media_type="image/png",
        filename=f"prediction_{plot_id}.png"
    )


@app.get("/plots")
async def list_prediction_plots():
    """List all generated prediction plots"""
    predictions_dir = "predictions"
    
    if not os.path.exists(predictions_dir):
        return {"plots": [], "total": 0}
    
    plot_files = [f for f in os.listdir(predictions_dir) if f.endswith('.png')]
    plot_files.sort(key=lambda x: os.path.getctime(os.path.join(predictions_dir, x)), reverse=True)
    
    plots_info = []
    for filename in plot_files:
        file_path = os.path.join(predictions_dir, filename)
        file_stat = os.stat(file_path)
        # Extract plot ID from filename (remove .png extension)
        plot_id = filename[:-4] if filename.endswith('.png') else filename
        plots_info.append({
            "plot_id": plot_id,
            "created": datetime.fromtimestamp(file_stat.st_ctime).isoformat(),
            "size_bytes": file_stat.st_size,
            "url": f"/plot/{plot_id}"
        })
    
    return {
        "plots": plots_info,
        "total": len(plots_info)
    }


@app.post("/scenario-all")
async def analyze_scenario_all_models(input_data: ScenarioInput):
    """Analyze a what-if scenario using all available models"""
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")
    
    try:
        # Prepare baseline and scenario data
        baseline_X = prepare_features(input_data.base_data.dict())
        
        scenario_data = input_data.base_data.dict()
        for key, change in input_data.changes.items():
            if key in scenario_data:
                scenario_data[key] += change
        scenario_X = prepare_features(scenario_data)
        
        # Get predictions from all models
        results = {}
        for model_name, model in models.items():
            baseline_pred = model.predict(baseline_X)[0]
            scenario_pred = model.predict(scenario_X)[0]
            revenue_change = scenario_pred - baseline_pred
            revenue_change_pct = (revenue_change / baseline_pred * 100) if baseline_pred > 0 else 0
            
            results[model_name] = {
                "baseline_revenue": float(baseline_pred),
                "scenario_revenue": float(scenario_pred),
                "revenue_change": float(revenue_change),
                "percentage_change": float(revenue_change_pct)
            }
        
        # Calculate statistics
        all_changes = [res["revenue_change"] for res in results.values()]
        all_pct_changes = [res["percentage_change"] for res in results.values()]
        
        return {
            "results": results,
            "statistics": {
                "mean_change": float(np.mean(all_changes)),
                "std_change": float(np.std(all_changes)),
                "mean_pct_change": float(np.mean(all_pct_changes)),
                "std_pct_change": float(np.std(all_pct_changes))
            },
            "changes": input_data.changes,
            "default_model": default_model_name,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*70)
    print("🚀 Starting Fitness Center Revenue Prediction API")
    print("="*70)
    print(f"\n📊 Loaded Models: {', '.join(models.keys())}")
    print(f"✨ Default Model: {default_model_name}")
    print("🌐 Server: http://localhost:8000")
    print("📖 Docs: http://localhost:8000/docs")
    print("\n💡 Available Endpoints:")
    print("   • GET  /models - List all models")
    print("   • POST /predict?model_name=<model>&generate_plot=true - Predict with plot")
    print("   • POST /predict-all - Compare all models")
    print("   • POST /scenario?model_name=<model> - Analyze scenario")
    print("   • POST /scenario-all - Compare scenarios across all models")
    print("   • GET  /plots - List all generated plot IDs")
    print("   • GET  /plot/{plot_id} - Download plot by ID")
    print("\n📊 Plot Generation:")
    print("   • Enabled by default in /predict endpoint")
    print("   • Returns plot_id in response")
    print("   • Use /plot/{plot_id} to retrieve the plot")
    print("📁 Plots saved to: ./predictions/")
    print("\n" + "="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")