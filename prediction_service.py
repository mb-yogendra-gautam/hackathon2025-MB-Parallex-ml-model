"""
Prediction Service for Fitness Center Revenue Forecasting
==========================================================

This module provides a production-ready service for making revenue predictions
using trained ML models.

Features:
- Load trained models
- Make single predictions
- Make batch predictions
- Simulate "what-if" scenarios
- Generate confidence intervals

Author: ML Pipeline Team
Date: 2025-11-01
"""

import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class RevenuePredictionService:
    """
    Service for making revenue predictions using trained ML models.
    """
    
    def __init__(self, model_path='model_random_forest.pkl', 
                 model_info_path='model_info.json'):
        """
        Initialize the prediction service.
        
        Args:
            model_path (str): Path to the trained model file
            model_info_path (str): Path to model metadata file
        """
        print("Initializing Revenue Prediction Service...")
        
        # Load the trained model
        self.model = joblib.load(model_path)
        print(f"✅ Model loaded from {model_path}")
        
        # Load model info
        with open(model_info_path, 'r') as f:
            self.model_info = json.load(f)
        
        self.feature_names = self.model_info['feature_names']
        print(f"✅ Model info loaded - requires {len(self.feature_names)} features")
        
    def prepare_input_features(self, input_data: Dict) -> pd.DataFrame:
        """
        Prepare input data into the format expected by the model.
        
        Args:
            input_data (dict): Dictionary with input parameters
            
        Returns:
            pd.DataFrame: Feature matrix ready for prediction
        """
        # Create a DataFrame with required features
        features = pd.DataFrame([input_data])
        
        # Ensure all required features are present
        for feature in self.feature_names:
            if feature not in features.columns:
                features[feature] = 0  # Default value
        
        # Select only the features used in training (in correct order)
        features = features[self.feature_names]
        
        return features
    
    def predict(self, input_data: Dict) -> Dict:
        """
        Make a single revenue prediction.
        
        Args:
            input_data (dict): Input features
            
        Returns:
            dict: Prediction results with confidence interval
        """
        # Prepare features
        X = self.prepare_input_features(input_data)
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        
        # Calculate confidence interval (using model uncertainty)
        # For tree-based models, we can use prediction variance
        if hasattr(self.model, 'estimators_'):
            # Get predictions from all trees
            tree_predictions = np.array([tree.predict(X)[0] 
                                        for tree in self.model.estimators_])
            
            # Calculate confidence interval (95%)
            confidence_interval = {
                'lower': np.percentile(tree_predictions, 2.5),
                'upper': np.percentile(tree_predictions, 97.5)
            }
        else:
            # Simple approximation for other models
            confidence_interval = {
                'lower': prediction * 0.95,
                'upper': prediction * 1.05
            }
        
        result = {
            'predicted_revenue': float(prediction),
            'confidence_interval': confidence_interval,
            'prediction_date': datetime.now().isoformat(),
            'model_used': self.model_info['best_model']
        }
        
        return result
    
    def predict_scenario(self, base_data: Dict, changes: Dict) -> Dict:
        """
        Predict revenue for a "what-if" scenario.
        
        Example: What if we add 3 staff members and increase marketing by $2000?
        
        Args:
            base_data (dict): Current/baseline data
            changes (dict): Changes to apply (e.g., {'staff_count': +3})
            
        Returns:
            dict: Comparison of baseline vs scenario prediction
        """
        # Predict baseline
        baseline_prediction = self.predict(base_data)
        
        # Apply changes to create scenario
        scenario_data = base_data.copy()
        for key, change in changes.items():
            if key in scenario_data:
                scenario_data[key] += change
            else:
                scenario_data[key] = change
        
        # Predict scenario
        scenario_prediction = self.predict(scenario_data)
        
        # Calculate impact
        revenue_change = (scenario_prediction['predicted_revenue'] - 
                         baseline_prediction['predicted_revenue'])
        revenue_change_pct = (revenue_change / 
                             baseline_prediction['predicted_revenue'] * 100)
        
        result = {
            'baseline': baseline_prediction,
            'scenario': scenario_prediction,
            'impact': {
                'revenue_change': float(revenue_change),
                'revenue_change_percentage': float(revenue_change_pct)
            },
            'changes_applied': changes
        }
        
        return result
    
    def predict_multiple_scenarios(self, base_data: Dict, 
                                   scenarios: List[Dict]) -> pd.DataFrame:
        """
        Compare multiple "what-if" scenarios.
        
        Args:
            base_data (dict): Baseline data
            scenarios (list): List of scenario dictionaries
            
        Returns:
            pd.DataFrame: Comparison table of all scenarios
        """
        results = []
        
        # Baseline
        baseline_pred = self.predict(base_data)
        results.append({
            'scenario': 'Baseline',
            'predicted_revenue': baseline_pred['predicted_revenue'],
            'change_vs_baseline': 0,
            'change_percentage': 0
        })
        
        # Each scenario
        for i, scenario in enumerate(scenarios, 1):
            scenario_name = scenario.get('name', f'Scenario {i}')
            changes = scenario.get('changes', {})
            
            prediction = self.predict_scenario(base_data, changes)
            
            results.append({
                'scenario': scenario_name,
                'predicted_revenue': prediction['scenario']['predicted_revenue'],
                'change_vs_baseline': prediction['impact']['revenue_change'],
                'change_percentage': prediction['impact']['revenue_change_percentage']
            })
        
        return pd.DataFrame(results)
    
    def forecast_future(self, current_data: Dict, months_ahead: int = 12,
                       growth_assumptions: Dict = None) -> pd.DataFrame:
        """
        Forecast revenue for multiple months into the future.
        
        Args:
            current_data (dict): Current month data
            months_ahead (int): Number of months to forecast
            growth_assumptions (dict): Expected monthly changes
                Example: {'member_count': 1.02, 'marketing_spend': 1.05}
                (1.02 = 2% growth, 1.05 = 5% growth)
            
        Returns:
            pd.DataFrame: Month-by-month forecast
        """
        if growth_assumptions is None:
            growth_assumptions = {
                'member_count': 1.02,     # 2% monthly growth
                'staff_count': 1.0,       # No change
                'marketing_spend': 1.0,   # No change
                'class_count': 1.0        # No change
            }
        
        forecasts = []
        data = current_data.copy()
        
        for month in range(1, months_ahead + 1):
            # Apply growth assumptions
            for key, growth_rate in growth_assumptions.items():
                if key in data:
                    data[key] *= growth_rate
            
            # Update time-dependent features
            if 'month' in data:
                data['month'] = ((data['month'] % 12) + 1)
            
            # Make prediction
            prediction = self.predict(data)
            
            forecasts.append({
                'month': month,
                'predicted_revenue': prediction['predicted_revenue'],
                'confidence_lower': prediction['confidence_interval']['lower'],
                'confidence_upper': prediction['confidence_interval']['upper'],
                'member_count': data.get('member_count', 0),
                'staff_count': data.get('staff_count', 0)
            })
        
        return pd.DataFrame(forecasts)
    
    def calculate_roi(self, investment: float, revenue_increase: float,
                     months: int = 12) -> Dict:
        """
        Calculate Return on Investment (ROI) for a proposed change.
        
        Args:
            investment (float): Upfront investment cost
            revenue_increase (float): Expected monthly revenue increase
            months (int): Time horizon for ROI calculation
            
        Returns:
            dict: ROI metrics
        """
        total_revenue_increase = revenue_increase * months
        net_profit = total_revenue_increase - investment
        roi = (net_profit / investment) * 100
        payback_months = investment / revenue_increase if revenue_increase > 0 else float('inf')
        
        return {
            'investment': investment,
            'monthly_revenue_increase': revenue_increase,
            'total_revenue_increase': total_revenue_increase,
            'net_profit': net_profit,
            'roi_percentage': roi,
            'payback_period_months': payback_months
        }


class SimulationEngine:
    """
    Advanced simulation engine for complex what-if analysis.
    """
    
    def __init__(self, prediction_service: RevenuePredictionService):
        """
        Initialize simulation engine.
        
        Args:
            prediction_service: Instance of RevenuePredictionService
        """
        self.prediction_service = prediction_service
    
    def simulate_staff_addition(self, current_data: Dict, 
                               num_staff: int,
                               avg_salary: float = 45000) -> Dict:
        """
        Simulate the impact of adding staff members.
        
        Args:
            current_data (dict): Current situation
            num_staff (int): Number of staff to add
            avg_salary (float): Average annual salary per staff
            
        Returns:
            dict: Simulation results with ROI
        """
        # Define the change
        changes = {'staff_count': num_staff}
        
        # Predict scenario
        result = self.prediction_service.predict_scenario(current_data, changes)
        
        # Calculate costs and ROI
        monthly_cost = (avg_salary * num_staff) / 12
        monthly_revenue_increase = result['impact']['revenue_change']
        
        roi = self.prediction_service.calculate_roi(
            investment=avg_salary * num_staff,  # Annual cost as investment
            revenue_increase=monthly_revenue_increase,
            months=12
        )
        
        result['financial_analysis'] = {
            'monthly_cost': monthly_cost,
            'monthly_net_benefit': monthly_revenue_increase - monthly_cost,
            'roi': roi
        }
        
        return result
    
    def simulate_marketing_campaign(self, current_data: Dict,
                                   monthly_budget: float,
                                   duration_months: int = 6,
                                   expected_conversion: float = 0.05) -> Dict:
        """
        Simulate the impact of a marketing campaign.
        
        Args:
            current_data (dict): Current situation
            monthly_budget (float): Monthly marketing spend
            duration_months (int): Campaign duration
            expected_conversion (float): Expected conversion rate
            
        Returns:
            dict: Campaign simulation results
        """
        changes = {'marketing_spend': monthly_budget}
        
        # Predict impact
        result = self.prediction_service.predict_scenario(current_data, changes)
        
        # Calculate campaign metrics
        total_investment = monthly_budget * duration_months
        monthly_revenue_increase = result['impact']['revenue_change']
        
        roi = self.prediction_service.calculate_roi(
            investment=total_investment,
            revenue_increase=monthly_revenue_increase,
            months=duration_months
        )
        
        result['campaign_analysis'] = {
            'monthly_budget': monthly_budget,
            'total_campaign_cost': total_investment,
            'expected_new_members': int(monthly_budget * expected_conversion),
            'roi': roi
        }
        
        return result
    
    def optimize_resource_allocation(self, current_data: Dict,
                                    budget: float) -> Dict:
        """
        Find the optimal allocation of budget across different levers.
        
        This is a simplified version. In production, you'd use
        optimization algorithms (scipy.optimize, etc.)
        
        Args:
            current_data (dict): Current situation
            budget (float): Total budget available
            
        Returns:
            dict: Recommended allocation
        """
        # Test different allocations
        scenarios = [
            {
                'name': 'Focus on Staff',
                'staff_investment': budget * 0.70,
                'marketing_investment': budget * 0.30
            },
            {
                'name': 'Focus on Marketing',
                'staff_investment': budget * 0.30,
                'marketing_investment': budget * 0.70
            },
            {
                'name': 'Balanced',
                'staff_investment': budget * 0.50,
                'marketing_investment': budget * 0.50
            }
        ]
        
        results = []
        
        for scenario in scenarios:
            # Calculate how many staff we can hire
            num_staff = int(scenario['staff_investment'] / 45000)
            marketing_spend = scenario['marketing_investment'] / 12  # Monthly
            
            changes = {
                'staff_count': num_staff,
                'marketing_spend': marketing_spend
            }
            
            prediction = self.prediction_service.predict_scenario(
                current_data, changes
            )
            
            results.append({
                'scenario': scenario['name'],
                'allocation': scenario,
                'predicted_revenue_increase': prediction['impact']['revenue_change'],
                'roi_percentage': (prediction['impact']['revenue_change'] * 12 / budget) * 100
            })
        
        # Find best scenario
        best_scenario = max(results, key=lambda x: x['roi_percentage'])
        
        return {
            'all_scenarios': results,
            'recommended': best_scenario
        }


# Example usage functions
def example_single_prediction():
    """Example: Make a single prediction."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Single Prediction")
    print("="*60)
    
    service = RevenuePredictionService()
    
    # Input data
    input_data = {
        'member_count': 120,
        'staff_count': 6,
        'marketing_spend': 2000,
        'class_count': 12,
        'month': 3,  # March
        'revenue_lag_1': 65000,
        'revenue_lag_2': 63000,
        'revenue_lag_3': 62000
    }
    
    # Make prediction
    result = service.predict(input_data)
    
    print(f"\nPredicted Revenue: ${result['predicted_revenue']:,.2f}")
    print(f"Confidence Interval: ${result['confidence_interval']['lower']:,.2f} "
          f"to ${result['confidence_interval']['upper']:,.2f}")
    
    return result


def example_what_if_scenario():
    """Example: What-if scenario analysis."""
    print("\n" + "="*60)
    print("EXAMPLE 2: What-If Scenario")
    print("="*60)
    
    service = RevenuePredictionService()
    
    # Current situation
    base_data = {
        'member_count': 120,
        'staff_count': 6,
        'marketing_spend': 2000,
        'class_count': 12,
        'month': 3,
        'revenue_lag_1': 65000
    }
    
    # What if we add 3 staff and double marketing?
    changes = {
        'staff_count': 3,
        'marketing_spend': 2000
    }
    
    result = service.predict_scenario(base_data, changes)
    
    print("\nBaseline Prediction:", f"${result['baseline']['predicted_revenue']:,.2f}")
    print("Scenario Prediction:", f"${result['scenario']['predicted_revenue']:,.2f}")
    print("\nImpact:")
    print(f"  Revenue Change: ${result['impact']['revenue_change']:,.2f}")
    print(f"  Percentage Change: {result['impact']['revenue_change_percentage']:.2f}%")
    
    return result


def example_multi_scenario_comparison():
    """Example: Compare multiple scenarios."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Multiple Scenario Comparison")
    print("="*60)
    
    service = RevenuePredictionService()
    
    base_data = {
        'member_count': 120,
        'staff_count': 6,
        'marketing_spend': 2000,
        'class_count': 12,
        'month': 3,
        'revenue_lag_1': 65000
    }
    
    scenarios = [
        {
            'name': 'Add Staff',
            'changes': {'staff_count': 3}
        },
        {
            'name': 'Increase Marketing',
            'changes': {'marketing_spend': 3000}
        },
        {
            'name': 'Add Classes',
            'changes': {'class_count': 5}
        },
        {
            'name': 'Combined Approach',
            'changes': {
                'staff_count': 2,
                'marketing_spend': 1500,
                'class_count': 3
            }
        }
    ]
    
    comparison = service.predict_multiple_scenarios(base_data, scenarios)
    
    print("\nScenario Comparison:")
    print(comparison.to_string(index=False))
    
    # Find best scenario
    best = comparison.loc[comparison['predicted_revenue'].idxmax()]
    print(f"\n🏆 Best Scenario: {best['scenario']}")
    print(f"   Predicted Revenue: ${best['predicted_revenue']:,.2f}")
    print(f"   Increase: {best['change_percentage']:.2f}%")
    
    return comparison


def example_future_forecast():
    """Example: Multi-month forecast."""
    print("\n" + "="*60)
    print("EXAMPLE 4: 12-Month Forecast")
    print("="*60)
    
    service = RevenuePredictionService()
    
    current_data = {
        'member_count': 120,
        'staff_count': 6,
        'marketing_spend': 2000,
        'class_count': 12,
        'month': 3,
        'revenue_lag_1': 65000
    }
    
    # Assume 2% member growth, 5% marketing increase
    growth_assumptions = {
        'member_count': 1.02,
        'marketing_spend': 1.05
    }
    
    forecast = service.forecast_future(
        current_data, 
        months_ahead=12,
        growth_assumptions=growth_assumptions
    )
    
    print("\n12-Month Revenue Forecast:")
    print(forecast.to_string(index=False))
    
    print(f"\nTotal Predicted Revenue: ${forecast['predicted_revenue'].sum():,.2f}")
    print(f"Average Monthly Revenue: ${forecast['predicted_revenue'].mean():,.2f}")
    
    return forecast


if __name__ == "__main__":
    """
    Run all examples.
    """
    
    print("\n" + "="*80)
    print("REVENUE PREDICTION SERVICE - EXAMPLES")
    print("="*80)
    
    try:
        # Run examples
        example_single_prediction()
        example_what_if_scenario()
        example_multi_scenario_comparison()
        example_future_forecast()
        
        print("\n" + "="*80)
        print("✅ ALL EXAMPLES COMPLETED SUCCESSFULLY!")
        print("="*80)
        
    except FileNotFoundError as e:
        print("\n❌ ERROR: Model files not found!")
        print("Please run model_training.py first to train the models.")
        print(f"Details: {e}")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("Please check that all required files are present.")