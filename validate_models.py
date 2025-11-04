"""Complete Model Validation Script"""
import requests
import json

BASE_URL = "http://localhost:8000"

def test_api_health():
    """Test if API is running"""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def run_all_validations():
    """Run all validation tests"""
    
    if not test_api_health():
        print("❌ API is not running! Start with: python api_server.py")
        return
    
    print("🔍 COMPREHENSIVE MODEL VALIDATION")
    print("="*50)
    
    # Test 1: Sanity Check
    print("\n1. SANITY CHECK")
    base_data = {
        "member_count": 100,
        "staff_count": 5,
        "marketing_spend": 1000,
        "class_count": 10,
        "month": 6,
        "revenue_lag_1": 25000
    }
    
    more_members = base_data.copy()
    more_members["member_count"] = 150
    
    base_result = requests.post(f"{BASE_URL}/predict", json=base_data).json()
    more_result = requests.post(f"{BASE_URL}/predict", json=more_members).json()
    
    if more_result['predicted_revenue'] > base_result['predicted_revenue']:
        print("✅ More members = more revenue")
    else:
        print("❌ Logic error detected")
    
    # Test 2: Revenue per member
    print("\n2. REVENUE PER MEMBER CHECK")
    revenue_per_member = base_result['predicted_revenue'] / 100
    print(f"Revenue per member: ${revenue_per_member:.2f}")
    
    if 30 <= revenue_per_member <= 200:
        print("✅ In reasonable range ($30-200)")
    else:
        print("⚠️  Outside typical range")
    
    # Test 3: Consistency
    print("\n3. CONSISTENCY CHECK")
    pred1 = requests.post(f"{BASE_URL}/predict", json=base_data).json()
    pred2 = requests.post(f"{BASE_URL}/predict", json=base_data).json()
    
    if abs(pred1['predicted_revenue'] - pred2['predicted_revenue']) < 0.01:
        print("✅ Model is deterministic")
    else:
        print("❌ Model is inconsistent")
    
    # Test 4: Edge cases
    print("\n4. EDGE CASE TEST")
    zero_members = base_data.copy()
    zero_members["member_count"] = 0
    
    zero_result = requests.post(f"{BASE_URL}/predict", json=zero_members).json()
    
    if zero_result['predicted_revenue'] < base_result['predicted_revenue']:
        print("✅ Zero members = lower revenue")
    else:
        print("❌ Zero members logic error")
    
    print("\n" + "="*50)
    print("VALIDATION COMPLETE!")
    print("✅ = Test passed")
    print("❌ = Test failed - review model")
    print("⚠️  = Warning - check if acceptable")

if __name__ == "__main__":
    run_all_validations()