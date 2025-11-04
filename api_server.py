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
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from enum import Enum
import joblib
import json
import numpy as np
import pandas as pd
from datetime import datetime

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
    member_count: int = Field(..., ge=0)
    staff_count: int = Field(..., ge=1)
    marketing_spend: float = Field(..., ge=0)
    class_count: int = Field(..., ge=0)
    month: int = Field(..., ge=1, le=12)
    new_members: Optional[int] = 0
    churned_members: Optional[int] = 0
    revenue_lag_1: Optional[float] = None
    
    class Config:
        schema_extra = {
            "example": {
                "member_count": 120,
                "staff_count": 6,
                "marketing_spend": 2000,
                "class_count": 12,
                "month": 3,
                "revenue_lag_1": 65000
            }
        }


class ScenarioInput(BaseModel):
    base_data: PredictionInput
    changes: Dict[str, float]


def prepare_features(data: Dict) -> pd.DataFrame:
    """Prepare features for prediction"""
    features = data.copy()
    
    # Add derived features
    if 'member_count' in features and 'staff_count' in features:
        features['members_per_staff'] = features['member_count'] / (features['staff_count'] + 1)
    
    if 'member_count' in features and 'class_count' in features:
        features['members_per_class'] = features['member_count'] / (features['class_count'] + 1)
    
    month = features.get('month', 1)
    features['month_sin'] = np.sin(2 * np.pi * month / 12)
    features['month_cos'] = np.cos(2 * np.pi * month / 12)
    features['quarter'] = (month - 1) // 3 + 1
    
    # Create DataFrame with all required features
    df = pd.DataFrame([features])
    for feature in model_info.get('feature_names', []):
        if feature not in df.columns:
            df[feature] = 0
    
    if model_info.get('feature_names'):
        df = df[model_info['feature_names']]
    
    return df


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
    model_name: Optional[str] = Query(None, description="Model to use (linear_regression, random_forest, xgboost)")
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
        
        return {
            "predicted_revenue": float(prediction),
            "confidence_interval": {
                "lower": float(prediction * 0.95),
                "upper": float(prediction * 1.05)
            },
            "timestamp": datetime.now().isoformat(),
            "model": selected_model_name
        }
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
    print("   • POST /predict?model_name=<model> - Predict with specific model")
    print("   • POST /predict-all - Compare all models")
    print("   • POST /scenario?model_name=<model> - Scenario with specific model")
    print("   • POST /scenario-all - Compare scenarios across all models")
    print("\n" + "="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")