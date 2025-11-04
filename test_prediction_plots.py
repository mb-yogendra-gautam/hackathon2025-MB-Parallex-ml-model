"""
Test Script for Prediction Plot Generation
===========================================

This script demonstrates how to use the API endpoints with plot generation.

Usage:
1. First, start the API server: python api_server.py
2. Then run this script: python test_prediction_plots.py
"""

import requests
import json

API_URL = "http://localhost:8000"

def test_single_prediction_with_plot():
    """Test single model prediction with plot generation"""
    print("\n" + "="*70)
    print("TEST 1: Single Model Prediction with Plot")
    print("="*70)
    
    # Prediction data
    data = {
        "member_count": 150,
        "staff_count": 8,
        "marketing_spend": 3000,
        "class_count": 15,
        "month": 3,
        "new_members": 10,
        "churned_members": 5,
        "revenue_lag_1": 75000
    }
    
    # Make prediction with Random Forest and generate plot
    response = requests.post(
        f"{API_URL}/predict?model_name=random_forest&generate_plot=true",
        json=data
    )
    
    if response.status_code == 200:
        result = response.json()
        print("\n✅ Prediction successful!")
        print(f"   Predicted Revenue: ${result['predicted_revenue']:,.2f}")
        print(f"   Confidence Interval: ${result['confidence_interval']['lower']:,.2f} - ${result['confidence_interval']['upper']:,.2f}")
        print(f"   Model: {result['model']}")
        
        if 'plot_id' in result:
            print(f"\n📊 Plot ID: {result['plot_id']}")
            print(f"   View at: {API_URL}/plot/{result['plot_id']}")
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)


def test_multi_model_comparison():
    """Test multi-model comparison (no plot)"""
    print("\n" + "="*70)
    print("TEST 2: Multi-Model Comparison (No Plot)")
    print("="*70)
    
    # Prediction data
    data = {
        "member_count": 150,
        "staff_count": 8,
        "marketing_spend": 3000,
        "class_count": 15,
        "month": 3,
        "revenue_lag_1": 75000
    }
    
    # Compare all models
    response = requests.post(
        f"{API_URL}/predict-all",
        json=data
    )
    
    if response.status_code == 200:
        result = response.json()
        print("\n✅ Comparison successful!")
        print("\nPredictions by Model:")
        for model_name, pred in result['predictions'].items():
            print(f"   {model_name}: ${pred['predicted_revenue']:,.2f}")
        
        print("\nStatistics:")
        print(f"   Mean: ${result['statistics']['mean']:,.2f}")
        print(f"   Range: ${result['statistics']['range']:,.2f}")
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)


def list_all_plots():
    """List all generated plots"""
    print("\n" + "="*70)
    print("Listing All Generated Plots")
    print("="*70)
    
    response = requests.get(f"{API_URL}/plots")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n📊 Total plots: {result['total']}")
        
        if result['plots']:
            print("\nAvailable plots (showing up to 5):")
            for plot in result['plots'][:5]:  # Show first 5
                print(f"   • Plot ID: {plot['plot_id']}")
                print(f"     Created: {plot['created']}")
                print(f"     URL: {API_URL}{plot['url']}")
                print()
        else:
            print("\nNo plots generated yet.")
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)


def check_server_health():
    """Check if server is running"""
    print("\n" + "="*70)
    print("Checking Server Health")
    print("="*70)
    
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            result = response.json()
            print(f"\n✅ Server is {result['status']}")
            print(f"   Models loaded: {result['models_loaded']}")
            print(f"   Available models: {', '.join(result['available_models'])}")
            return True
        else:
            print(f"❌ Server returned status: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Is it running?")
        print("   Start the server with: python api_server.py")
        return False


if __name__ == "__main__":
    print("\n" + "="*70)
    print("PREDICTION PLOT GENERATION TEST SUITE")
    print("="*70)
    
    # Check if server is running
    if not check_server_health():
        print("\n⚠️  Please start the API server first:")
        print("   python api_server.py")
        exit(1)
    
    # Run tests
    try:
        test_single_prediction_with_plot()
        test_multi_model_comparison()
        list_all_plots()
        
        print("\n" + "="*70)
        print("✅ ALL TESTS COMPLETED!")
        print("="*70)
        print("\n💡 Plot Generation:")
        print("   • Only /predict endpoint generates plots")
        print("   • Plots are identified by unique UUIDs")
        print("   • Use /plot/{plot_id} to retrieve plots")
        print(f"\n📊 Check: {API_URL}/plots to see all available plots")
        print(f"📁 Or view: ./predictions/ folder")
        
    except Exception as e:
        print(f"\n❌ Error running tests: {e}")
        import traceback
        traceback.print_exc()

