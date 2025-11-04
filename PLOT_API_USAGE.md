# Plot Generation API - Quick Reference

## Overview

Plot generation is **only available in the `/predict` endpoint**. Each plot is assigned a unique UUID that you use to retrieve it.

---

## Making a Prediction with Plot

### Request
```bash
POST /predict?model_name=random_forest&generate_plot=true
Content-Type: application/json

{
  "member_count": 150,
  "staff_count": 8,
  "marketing_spend": 3000,
  "class_count": 15,
  "month": 3,
  "revenue_lag_1": 75000
}
```

### Response
```json
{
  "predicted_revenue": 85230.50,
  "confidence_interval": {
    "lower": 80969.00,
    "upper": 89492.00
  },
  "timestamp": "2025-11-04T14:30:22",
  "model": "random_forest",
  "plot_id": "a3b5c7d9-e1f2-4a5b-8c9d-0e1f2a3b4c5d"
}
```

**Key Field**: `plot_id` - Use this UUID to retrieve the plot

---

## Retrieving a Plot

### Using the Plot ID
```bash
GET /plot/{plot_id}
```

Example:
```bash
GET /plot/a3b5c7d9-e1f2-4a5b-8c9d-0e1f2a3b4c5d
```

Returns: PNG image file

### Direct Browser Access
```
http://localhost:8000/plot/a3b5c7d9-e1f2-4a5b-8c9d-0e1f2a3b4c5d
```

---

## Listing All Plots

### Request
```bash
GET /plots
```

### Response
```json
{
  "plots": [
    {
      "plot_id": "a3b5c7d9-e1f2-4a5b-8c9d-0e1f2a3b4c5d",
      "created": "2025-11-04T14:30:22",
      "size_bytes": 145632,
      "url": "/plot/a3b5c7d9-e1f2-4a5b-8c9d-0e1f2a3b4c5d"
    },
    {
      "plot_id": "b4c6d8e0-f3g4-5b6c-9d0e-1f2a3b4c5d6e",
      "created": "2025-11-04T14:25:15",
      "size_bytes": 148921,
      "url": "/plot/b4c6d8e0-f3g4-5b6c-9d0e-1f2a3b4c5d6e"
    }
  ],
  "total": 2
}
```

---

## Python Example

```python
import requests

API_URL = "http://localhost:8000"

# Step 1: Make prediction with plot
response = requests.post(
    f"{API_URL}/predict?model_name=random_forest&generate_plot=true",
    json={
        "member_count": 150,
        "staff_count": 8,
        "marketing_spend": 3000,
        "class_count": 15,
        "month": 3
    }
)

result = response.json()
print(f"Prediction: ${result['predicted_revenue']:,.2f}")
plot_id = result.get('plot_id')

if plot_id:
    print(f"Plot ID: {plot_id}")
    
    # Step 2: Download the plot
    plot_response = requests.get(f"{API_URL}/plot/{plot_id}")
    with open("my_prediction.png", "wb") as f:
        f.write(plot_response.content)
    print("Plot saved to my_prediction.png")
```

---

## JavaScript Example

```javascript
// Step 1: Make prediction with plot
const response = await fetch('http://localhost:8000/predict?generate_plot=true', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    member_count: 150,
    staff_count: 8,
    marketing_spend: 3000,
    class_count: 15,
    month: 3
  })
});

const result = await response.json();
console.log(`Prediction: $${result.predicted_revenue.toFixed(2)}`);

// Step 2: Display the plot
if (result.plot_id) {
  const plotUrl = `http://localhost:8000/plot/${result.plot_id}`;
  document.getElementById('prediction-plot').src = plotUrl;
}
```

---

## Plot Contents

Each plot shows:
- **Left Panel**: Predicted revenue with 95% confidence interval
- **Right Panel**: Key input features (member count, staff, marketing spend, classes)
- **Format**: High-resolution PNG (300 DPI)
- **Size**: 14" x 6"

---

## Disabling Plot Generation

To make predictions without generating plots:

```bash
POST /predict?model_name=random_forest&generate_plot=false
```

Response will NOT include `plot_id` field.

---

## Storage

- Plots saved to: `./predictions/`
- Filename format: `{plot_id}.png`
- Each plot is uniquely identified by UUID

---

## Other Endpoints (No Plot Generation)

These endpoints do **NOT** generate plots:

- `POST /predict-all` - Compare all models
- `POST /scenario` - Scenario analysis
- `POST /scenario-all` - Multi-model scenario

---

## Testing

Run the test script to validate the implementation:

```bash
# Start server
python api_server.py

# In another terminal
python test_prediction_plots.py
```

---

## Quick Tips

✅ **Always save the `plot_id`** from the prediction response  
✅ **Use the plot ID** to retrieve plots later  
✅ **Enable by default** - plots help with validation  
✅ **Store plot IDs** with predictions in your database  
✅ **Clean up old plots** periodically in production  

---

## API Summary

| Endpoint | Method | Plot? | Returns |
|----------|--------|-------|---------|
| `/predict` | POST | ✅ Yes | Prediction + plot_id |
| `/plot/{plot_id}` | GET | N/A | PNG image |
| `/plots` | GET | N/A | List of plot IDs |
| `/predict-all` | POST | ❌ No | Multiple predictions |
| `/scenario` | POST | ❌ No | Scenario analysis |

---

For complete API documentation, visit: `http://localhost:8000/docs`

