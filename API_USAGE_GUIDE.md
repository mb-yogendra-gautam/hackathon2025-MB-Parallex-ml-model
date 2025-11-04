# API Usage Guide - Multi-Model Support

## Overview

The API server has been updated to support all three trained models:

- **Linear Regression** (default)
- **Random Forest**
- **XGBoost**

## Quick Start

1. **Start the API server:**

   ```bash
   python api_server.py
   ```

2. **Run the test suite:**

   ```bash
   python test_all_models.py
   ```

3. **Access API documentation:**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

## Available Endpoints

### 1. List Available Models

```bash
GET /models
```

**Example:**

```bash
curl http://localhost:8000/models
```

**Response:**

```json
{
  "models": ["linear_regression", "random_forest", "xgboost"],
  "default_model": "linear_regression",
  "total_models": 3
}
```

### 2. Predict with Specific Model

```bash
POST /predict?model_name=<model_name>
```

**Example:**

```bash
curl -X POST http://localhost:8000/predict?model_name=random_forest \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Required Fields:**
- `member_count`, `staff_count`, `trainer_count`: Team size
- `marketing_spend`: Daily marketing budget
- `class_count`: Number of classes per day
- `daily_visitors`: Daily visitor count
- `month`, `day_of_week`: Date information

**Optional Fields (recommended for better accuracy):**
- Revenue streams: `membership_revenue`, `class_revenue`, `pt_revenue`, etc.
- Lag features: Historical values from 1, 7, and 14 days ago
- Rolling features: 7, 14, and 30-day averages and standard deviations
- Member dynamics: `new_members`, `churned_members`

See `/docs` for complete field descriptions.

**Models:**

- `linear_regression` (default if not specified)
- `random_forest`
- `xgboost`

### 3. Compare All Models

```bash
POST /predict-all
```

**Example:**

```bash
curl -X POST http://localhost:8000/predict-all \
  -H "Content-Type: application/json" \
  -d '{
    "member_count": 300,
    "staff_count": 12,
    "trainer_count": 8,
    "marketing_spend": 150,
    "class_count": 8,
    "daily_visitors": 105,
    "membership_revenue": 9500,
    "class_revenue": 1575,
    "pt_revenue": 4200,
    "month": 3,
    "day_of_week": 2,
    "total_revenue_lag_1": 5200
  }'
```

**Response:**

```json
{
  "predictions": {
    "linear_regression": {
      "predicted_revenue": 72500.5,
      "confidence_interval": { "lower": 68875.48, "upper": 76125.53 }
    },
    "random_forest": {
      "predicted_revenue": 73200.25,
      "confidence_interval": { "lower": 69540.24, "upper": 76860.26 }
    },
    "xgboost": {
      "predicted_revenue": 72800.75,
      "confidence_interval": { "lower": 69160.71, "upper": 76440.79 }
    }
  },
  "statistics": {
    "mean": 72833.83,
    "std": 287.45,
    "min": 72500.5,
    "max": 73200.25,
    "range": 699.75
  }
}
```

### 4. Scenario Analysis with Specific Model

```bash
POST /scenario?model_name=<model_name>
```

**Example:**

```bash
curl -X POST http://localhost:8000/scenario?model_name=xgboost \
  -H "Content-Type: application/json" \
  -d '{
    "base_data": {
      "member_count": 300,
      "staff_count": 12,
      "trainer_count": 8,
      "marketing_spend": 150,
      "class_count": 8,
      "daily_visitors": 105,
      "membership_revenue": 9500,
      "class_revenue": 1575,
      "pt_revenue": 4200,
      "month": 3,
      "day_of_week": 2,
      "total_revenue_lag_1": 5200
    },
    "changes": {
      "marketing_spend": 50,
      "staff_count": 2,
      "trainer_count": 1,
      "class_count": 3
    }
  }'
```

### 5. Scenario Analysis - Compare All Models

```bash
POST /scenario-all
```

**Example:**

```bash
curl -X POST http://localhost:8000/scenario-all \
  -H "Content-Type: application/json" \
  -d '{
    "base_data": {
      "member_count": 300,
      "staff_count": 12,
      "trainer_count": 8,
      "marketing_spend": 150,
      "class_count": 8,
      "daily_visitors": 105,
      "month": 3,
      "day_of_week": 2,
      "total_revenue_lag_1": 5200
    },
    "changes": {
      "marketing_spend": 50,
      "staff_count": 2
    }
  }'
```

**Response:**

```json
{
  "results": {
    "linear_regression": {
      "baseline_revenue": 72500.5,
      "scenario_revenue": 75200.3,
      "revenue_change": 2699.8,
      "percentage_change": 3.72
    },
    "random_forest": {
      "baseline_revenue": 73200.25,
      "scenario_revenue": 75800.5,
      "revenue_change": 2600.25,
      "percentage_change": 3.55
    },
    "xgboost": {
      "baseline_revenue": 72800.75,
      "scenario_revenue": 75500.2,
      "revenue_change": 2699.45,
      "percentage_change": 3.71
    }
  },
  "statistics": {
    "mean_change": 2666.5,
    "std_change": 50.15,
    "mean_pct_change": 3.66,
    "std_pct_change": 0.08
  }
}
```

## Testing with Python

### Test Individual Models

```python
import requests

test_data = {
    "member_count": 300,
    "staff_count": 12,
    "trainer_count": 8,
    "marketing_spend": 150,
    "class_count": 8,
    "daily_visitors": 105,
    "membership_revenue": 9500,
    "class_revenue": 1575,
    "pt_revenue": 4200,
    "month": 3,
    "day_of_week": 2,
    "total_revenue_lag_1": 5200,
    "total_revenue_lag_7": 5100,
    "member_count_lag_1": 298,
    "daily_visitors_lag_1": 103,
    "total_revenue_rolling_mean_7": 5150,
    "member_count_rolling_mean_7": 298
}

# Test Linear Regression
response = requests.post(
    "http://localhost:8000/predict?model_name=linear_regression",
    json=test_data
)
print(response.json())

# Test Random Forest
response = requests.post(
    "http://localhost:8000/predict?model_name=random_forest",
    json=test_data
)
print(response.json())

# Test XGBoost
response = requests.post(
    "http://localhost:8000/predict?model_name=xgboost",
    json=test_data
)
print(response.json())
```

### Compare All Models at Once

```python
import requests

test_data = {
    "member_count": 300,
    "staff_count": 12,
    "trainer_count": 8,
    "marketing_spend": 150,
    "class_count": 8,
    "daily_visitors": 105,
    "membership_revenue": 9500,
    "class_revenue": 1575,
    "pt_revenue": 4200,
    "month": 3,
    "day_of_week": 2,
    "total_revenue_lag_1": 5200,
    "total_revenue_lag_7": 5100,
    "member_count_lag_1": 298,
    "daily_visitors_lag_1": 103,
    "total_revenue_rolling_mean_7": 5150
}

response = requests.post(
    "http://localhost:8000/predict-all",
    json=test_data
)
result = response.json()

print("Predictions:")
for model, pred in result['predictions'].items():
    print(f"{model}: ${pred['predicted_revenue']:,.2f}")

print(f"\nMean: ${result['statistics']['mean']:,.2f}")
print(f"Std: ${result['statistics']['std']:,.2f}")
```

## Notes

- If no `model_name` is specified in `/predict` or `/scenario`, the default model (Linear Regression) will be used.
- The `/predict-all` and `/scenario-all` endpoints automatically use all available models for comparison.
- Confidence intervals are calculated as ±5% of the predicted value (can be adjusted based on model validation metrics).

## Error Handling

If you specify an invalid model name:

```json
{
  "detail": "Model 'invalid_model' not found. Available models: ['linear_regression', 'random_forest', 'xgboost']"
}
```

If the API server is not properly loaded:

```json
{
  "detail": "No models loaded"
}
```
