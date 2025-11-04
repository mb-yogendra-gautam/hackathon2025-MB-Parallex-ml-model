"""
Test script to compare predictions across all three ML models
===============================================================

This script demonstrates how to use the API endpoints to test
all three models (Linear Regression, Random Forest, XGBoost).

Usage:
    1. Start the API server: python api_server.py
    2. Run this script: python test_all_models.py
"""

import requests
import json
from datetime import datetime

# API Base URL
BASE_URL = "http://localhost:8000"

# Sample test data
test_data = {
    "member_count": 120,
    "staff_count": 6,
    "marketing_spend": 2000,
    "class_count": 12,
    "month": 3,
    "new_members": 10,
    "churned_members": 5,
    "revenue_lag_1": 65000
}

# Scenario test data
scenario_data = {
    "base_data": test_data,
    "changes": {
        "marketing_spend": 500,  # Increase marketing by $500
        "staff_count": 1,         # Add 1 more staff member
        "class_count": 3          # Add 3 more classes
    }
}


def print_header(title):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def test_health_check():
    """Test the health check endpoint"""
    print_header("Health Check")
    response = requests.get(f"{BASE_URL}/health")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def test_list_models():
    """List all available models"""
    print_header("Available Models")
    response = requests.get(f"{BASE_URL}/models")
    data = response.json()
    print(json.dumps(data, indent=2))
    return data


def test_predict_with_specific_model(model_name):
    """Test prediction with a specific model"""
    print_header(f"Prediction with {model_name}")
    response = requests.post(
        f"{BASE_URL}/predict?model_name={model_name}",
        json=test_data
    )
    data = response.json()
    print(f"Model: {data['model']}")
    print(f"Predicted Revenue: ${data['predicted_revenue']:,.2f}")
    print(f"Confidence Interval: ${data['confidence_interval']['lower']:,.2f} - ${data['confidence_interval']['upper']:,.2f}")
    return data


def test_predict_all_models():
    """Test predictions with all models"""
    print_header("Compare All Models - Single Prediction")
    response = requests.post(f"{BASE_URL}/predict-all", json=test_data)
    data = response.json()
    
    print("\nPredictions by Model:")
    for model_name, pred in data['predictions'].items():
        print(f"  {model_name:20s}: ${pred['predicted_revenue']:,.2f}")
    
    print("\nStatistics:")
    print(f"  Mean:  ${data['statistics']['mean']:,.2f}")
    print(f"  Std:   ${data['statistics']['std']:,.2f}")
    print(f"  Min:   ${data['statistics']['min']:,.2f}")
    print(f"  Max:   ${data['statistics']['max']:,.2f}")
    print(f"  Range: ${data['statistics']['range']:,.2f}")
    
    return data


def test_scenario_with_specific_model(model_name):
    """Test scenario analysis with a specific model"""
    print_header(f"Scenario Analysis with {model_name}")
    response = requests.post(
        f"{BASE_URL}/scenario?model_name={model_name}",
        json=scenario_data
    )
    data = response.json()
    print(f"Model: {data['model']}")
    print(f"Baseline Revenue: ${data['baseline_revenue']:,.2f}")
    print(f"Scenario Revenue: ${data['scenario_revenue']:,.2f}")
    print(f"Revenue Change:   ${data['impact']['revenue_change']:,.2f} ({data['impact']['percentage_change']:.2f}%)")
    return data


def test_scenario_all_models():
    """Test scenario analysis with all models"""
    print_header("Compare All Models - Scenario Analysis")
    response = requests.post(f"{BASE_URL}/scenario-all", json=scenario_data)
    data = response.json()
    
    print("\nScenario: Increase marketing $500, add 1 staff, add 3 classes")
    print("\nResults by Model:")
    for model_name, result in data['results'].items():
        print(f"\n  {model_name}:")
        print(f"    Baseline:  ${result['baseline_revenue']:,.2f}")
        print(f"    Scenario:  ${result['scenario_revenue']:,.2f}")
        print(f"    Change:    ${result['revenue_change']:,.2f} ({result['percentage_change']:.2f}%)")
    
    print("\nStatistics:")
    print(f"  Mean Change:     ${data['statistics']['mean_change']:,.2f}")
    print(f"  Std Change:      ${data['statistics']['std_change']:,.2f}")
    print(f"  Mean % Change:   {data['statistics']['mean_pct_change']:.2f}%")
    
    return data


def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("  ML Model Comparison Test Suite")
    print("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 70)
    
    try:
        # Check if server is running
        test_health_check()
        
        # List available models
        models_data = test_list_models()
        available_models = models_data.get('models', [])
        
        # Test each model individually
        print_header("Testing Individual Models")
        for model_name in available_models:
            test_predict_with_specific_model(model_name)
        
        # Compare all models
        test_predict_all_models()
        
        # Test scenario analysis for each model
        print_header("Scenario Analysis - Individual Models")
        for model_name in available_models:
            test_scenario_with_specific_model(model_name)
        
        # Compare scenarios across all models
        test_scenario_all_models()
        
        print_header("✅ All Tests Completed Successfully!")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Cannot connect to API server!")
        print("   Please make sure the server is running:")
        print("   python api_server.py")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

