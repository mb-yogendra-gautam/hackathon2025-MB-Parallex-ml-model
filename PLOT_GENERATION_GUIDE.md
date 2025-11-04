# Prediction Plot Generation Guide

## Overview

The ML model API now automatically generates beautiful, informative plots for every prediction request. This feature helps visualize predictions, compare models, and analyze scenarios with rich graphical representations.

## Features

### 📊 Three Types of Plots

1. **Single Prediction Plots** - Show individual model predictions with confidence intervals
2. **Multi-Model Comparison Plots** - Compare predictions across all models side-by-side
3. **Scenario Analysis Plots** - Visualize baseline vs scenario comparisons with impact analysis

## Plot Generation is Automatic

By default, **all prediction endpoints generate plots automatically**. You can disable this by setting `generate_plot=false` in the query parameters.

## API Endpoints with Plot Generation

### 1. Single Model Prediction
```bash
POST /predict?model_name=random_forest&generate_plot=true
```

**Request Body:**
```json
{
  "member_count": 150,
  "staff_count": 8,
  "marketing_spend": 3000,
  "class_count": 15,
  "month": 3,
  "revenue_lag_1": 75000
}
```

**Response includes:**
```json
{
  "predicted_revenue": 85230.50,
  "confidence_interval": {
    "lower": 80969.00,
    "upper": 89492.00
  },
  "plot_path": "predictions/prediction_random_forest_20251104_143022.png",
  "plot_filename": "prediction_random_forest_20251104_143022.png",
  "model": "random_forest"
}
```

**Plot shows:**
- Predicted revenue with confidence intervals
- Key input features (member count, staff, marketing spend, classes)

---

### 2. Multi-Model Comparison
```bash
POST /predict-all?generate_plot=true
```

**Request Body:** (same as above)

**Response includes:**
```json
{
  "predictions": {
    "linear_regression": { "predicted_revenue": 83450.25, ... },
    "random_forest": { "predicted_revenue": 85230.50, ... },
    "xgboost": { "predicted_revenue": 86100.75, ... }
  },
  "statistics": {
    "mean": 84927.17,
    "std": 1093.54,
    "min": 83450.25,
    "max": 86100.75,
    "range": 2650.50
  },
  "plot_path": "predictions/prediction_comparison_20251104_143055.png",
  "plot_filename": "prediction_comparison_20251104_143055.png"
}
```

**Plot shows:**
- Bar chart comparing predictions from all models
- Confidence intervals for each model
- Statistics summary (mean, min, max, range)

---

### 3. Scenario Analysis
```bash
POST /scenario?model_name=xgboost&generate_plot=true
```

**Request Body:**
```json
{
  "base_data": {
    "member_count": 150,
    "staff_count": 8,
    "marketing_spend": 3000,
    "class_count": 15,
    "month": 3,
    "revenue_lag_1": 75000
  },
  "changes": {
    "marketing_spend": 1000,
    "staff_count": 2,
    "class_count": 3
  }
}
```

**Response includes:**
```json
{
  "baseline_revenue": 85230.50,
  "scenario_revenue": 92145.75,
  "impact": {
    "revenue_change": 6915.25,
    "percentage_change": 8.11
  },
  "plot_path": "predictions/scenario_xgboost_20251104_143130.png",
  "plot_filename": "scenario_xgboost_20251104_143130.png"
}
```

**Plot shows:**
- Baseline vs Scenario revenue comparison
- Impact amount and percentage
- All changes made in the scenario

---

## Accessing Generated Plots

### View All Plots
```bash
GET /plots
```

Returns a list of all generated plots with metadata:
```json
{
  "plots": [
    {
      "filename": "prediction_random_forest_20251104_143022.png",
      "created": "2025-11-04T14:30:22",
      "size_bytes": 145632,
      "url": "/plot/prediction_random_forest_20251104_143022.png"
    },
    ...
  ],
  "total": 15
}
```

### Download a Specific Plot
```bash
GET /plot/{filename}
```

Example:
```bash
GET /plot/prediction_random_forest_20251104_143022.png
```

Returns the PNG image file that can be viewed in a browser or downloaded.

---

## Plot Storage

All plots are saved in the `./predictions/` directory with timestamped filenames:

- Single predictions: `prediction_{model_name}_{timestamp}.png`
- Multi-model comparisons: `prediction_comparison_{timestamp}.png`
- Scenarios: `scenario_{model_name}_{timestamp}.png`

---

## Using the Test Script

A comprehensive test script is provided to demonstrate all plot generation features:

```bash
# 1. Start the API server
python api_server.py

# 2. In another terminal, run the test script
python test_prediction_plots.py
```

The test script will:
1. Check server health
2. Make a single prediction with plot
3. Compare all models with plot
4. Run a scenario analysis with plot
5. List all generated plots

---

## Disabling Plot Generation

To disable plot generation for a specific request:

```bash
POST /predict?generate_plot=false
```

This is useful when:
- You only need the numerical prediction
- You're making many rapid predictions
- You want to reduce server load

---

## Plot Customization

The plots use a modern color scheme and include:
- High-resolution output (300 DPI)
- Professional formatting
- Clear labels and titles
- Grid lines for readability
- Value annotations on charts

---

## Python Usage Example

```python
import requests

API_URL = "http://localhost:8000"

# Make prediction with plot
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
print(f"Plot saved: {result['plot_filename']}")

# Download the plot
plot_response = requests.get(f"{API_URL}/plot/{result['plot_filename']}")
with open("my_prediction.png", "wb") as f:
    f.write(plot_response.content)
```

---

## JavaScript/Frontend Usage Example

```javascript
// Make prediction with plot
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

// Display the plot
const plotUrl = `http://localhost:8000/plot/${result.plot_filename}`;
document.getElementById('plot-img').src = plotUrl;
```

---

## Benefits

✅ **Visual Confirmation** - See predictions graphically for better understanding  
✅ **Model Comparison** - Easily compare predictions across different models  
✅ **Impact Analysis** - Visualize the effect of scenario changes  
✅ **Stakeholder Communication** - Share professional plots with non-technical users  
✅ **Decision Support** - Make better decisions with visual data  
✅ **Audit Trail** - Keep a visual record of all predictions made  

---

## Technical Details

- **Image Format:** PNG (high quality, widely compatible)
- **Resolution:** 300 DPI (print quality)
- **Size:** Typically 14" x 6" per plot
- **Backend:** Matplotlib with Agg (non-interactive) backend
- **Thread-Safe:** Safe for concurrent requests
- **Storage:** Automatic cleanup recommended for production

---

## Troubleshooting

### Plots Not Generating?

1. Check that matplotlib is installed: `pip install matplotlib seaborn`
2. Verify the `predictions/` directory is writable
3. Check server logs for error messages

### Can't View Plots?

1. Ensure the API server is running
2. Check the plot filename in the response
3. Try accessing: `http://localhost:8000/plots` to list all plots

### Storage Issues?

Consider implementing automatic cleanup:
```python
# Delete plots older than 7 days
import os
import time
for file in os.listdir("predictions"):
    file_path = os.path.join("predictions", file)
    if time.time() - os.path.getctime(file_path) > 7 * 86400:
        os.remove(file_path)
```

---

## Next Steps

- Integrate plot generation into your frontend application
- Customize plot colors and styles to match your brand
- Add plot generation to automated reporting workflows
- Archive important plots for historical analysis

For more information, see the API documentation at `http://localhost:8000/docs`

