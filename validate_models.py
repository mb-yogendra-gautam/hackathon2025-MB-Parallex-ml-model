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
        # Core business metrics
        "member_count": 250,
        "staff_count": 10,
        "trainer_count": 6,
        "marketing_spend": 120,
        "class_count": 7,
        "daily_visitors": 87,
        
        # Revenue streams
        "membership_revenue": 7900,
        "class_revenue": 1300,
        "pt_revenue": 3500,
        "retail_revenue": 390,
        "spa_revenue": 240,
        "juice_bar_revenue": 305,
        "dropin_revenue": 100,
        
        # Member dynamics
        "new_members": 2,
        "churned_members": 1,
        
        # Date features
        "month": 6,
        "day_of_week": 3,  # Thursday
        "is_weekend": 0,
        "is_monday": 0,
        "is_holiday_season": 0,
        "is_new_year": 0,
        "is_summer": 1,
        
        # Lag features
        "total_revenue_lag_1": 4300,
        "total_revenue_lag_7": 4250,
        "total_revenue_lag_14": 4100,
        
        "member_count_lag_1": 248,
        "member_count_lag_7": 245,
        "member_count_lag_14": 240,
        
        "daily_visitors_lag_1": 85,
        "daily_visitors_lag_7": 83,
        "daily_visitors_lag_14": 80,
        
        "marketing_spend_lag_1": 118,
        "marketing_spend_lag_7": 115,
        "marketing_spend_lag_14": 110,
        
        "class_revenue_lag_1": 1280,
        "class_revenue_lag_7": 1250,
        "class_revenue_lag_14": 1200,
        
        "pt_revenue_lag_1": 3450,
        "pt_revenue_lag_7": 3400,
        "pt_revenue_lag_14": 3300,
        
        # Rolling features (7-day averages)
        "total_revenue_rolling_mean_7": 4280,
        "total_revenue_rolling_std_7": 200,
        "member_count_rolling_mean_7": 247,
        "member_count_rolling_std_7": 6,
        "daily_visitors_rolling_mean_7": 84,
        "daily_visitors_rolling_std_7": 4,
        
        # Rolling features (14-day averages)
        "total_revenue_rolling_mean_14": 4250,
        "total_revenue_rolling_std_14": 230,
        "member_count_rolling_mean_14": 245,
        "member_count_rolling_std_14": 8,
        "daily_visitors_rolling_mean_14": 83,
        "daily_visitors_rolling_std_14": 5,
        
        # Rolling features (30-day averages)
        "total_revenue_rolling_mean_30": 4200,
        "total_revenue_rolling_std_30": 280,
        "member_count_rolling_mean_30": 242,
        "member_count_rolling_std_30": 10,
        "daily_visitors_rolling_mean_30": 81,
        "daily_visitors_rolling_std_30": 7
    }
    
    more_members = base_data.copy()
    more_members["member_count"] = 350  # Increase from 250 to 350
    
    base_result = requests.post(f"{BASE_URL}/predict", json=base_data).json()
    more_result = requests.post(f"{BASE_URL}/predict", json=more_members).json()
    
    if more_result['predicted_revenue'] > base_result['predicted_revenue']:
        print("✅ More members = more revenue")
    else:
        print("❌ Logic error detected")
    
    # Test 2: Revenue per member (daily)
    print("\n2. REVENUE PER MEMBER CHECK (Daily)")
    revenue_per_member = base_result['predicted_revenue'] / base_data['member_count']
    print(f"Daily revenue per member: ${revenue_per_member:.2f}")
    
    if 10 <= revenue_per_member <= 30:
        print("✅ In reasonable range ($10-30 per day)")
    else:
        print("⚠️  Outside typical range (expected $10-30 per day)")
    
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