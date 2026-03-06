"""
EcoLens India — Backend API
================================
Environmental Intelligence Dashboard
ML-powered weather predictions using scikit-learn

Data Sources (integrate with real API keys):
  - OpenAQ API: https://api.openaq.org/v2/latest
  - OpenWeather API: https://api.openweathermap.org/data/2.5/weather
  - IMD Open Data: https://mausam.imd.gov.in/

Install: pip install flask flask-cors scikit-learn numpy pandas requests
Run:     python ecolens_backend.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import json
import datetime
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# INDIAN CITIES COORDINATES + BASELINE DATA
# ─────────────────────────────────────────────────────────────
INDIA_CITIES = {
    "Delhi":         {"lat": 28.6139, "lon": 77.2090, "state": "Delhi"},
    "Mumbai":        {"lat": 19.0760, "lon": 72.8777, "state": "Maharashtra"},
    "Kolkata":       {"lat": 22.5726, "lon": 88.3639, "state": "West Bengal"},
    "Chennai":       {"lat": 13.0827, "lon": 80.2707, "state": "Tamil Nadu"},
    "Bengaluru":     {"lat": 12.9716, "lon": 77.5946, "state": "Karnataka"},
    "Hyderabad":     {"lat": 17.3850, "lon": 78.4867, "state": "Telangana"},
    "Ahmedabad":     {"lat": 23.0225, "lon": 72.5714, "state": "Gujarat"},
    "Pune":          {"lat": 18.5204, "lon": 73.8567, "state": "Maharashtra"},
    "Jaipur":        {"lat": 26.9124, "lon": 75.7873, "state": "Rajasthan"},
    "Lucknow":       {"lat": 26.8467, "lon": 80.9462, "state": "Uttar Pradesh"},
    "Patna":         {"lat": 25.5941, "lon": 85.1376, "state": "Bihar"},
    "Bhopal":        {"lat": 23.2599, "lon": 77.4126, "state": "Madhya Pradesh"},
    "Nagpur":        {"lat": 21.1458, "lon": 79.0882, "state": "Maharashtra"},
    "Visakhapatnam": {"lat": 17.6868, "lon": 83.2185, "state": "Andhra Pradesh"},
    "Coimbatore":    {"lat": 11.0168, "lon": 76.9558, "state": "Tamil Nadu"},
}

# ─────────────────────────────────────────────────────────────
# DATA SIMULATION (replace with real API calls in production)
# ─────────────────────────────────────────────────────────────

def simulate_openaq_response(city_name: str, days: int = 30) -> list[dict]:
    """
    Simulates OpenAQ API response.
    
    Real API call:
        GET https://api.openaq.org/v2/latest?city={city}&country=IN&limit=100
        Headers: {"X-API-Key": "YOUR_OPENAQ_KEY"}
    """
    np.random.seed(hash(city_name) % 2**32)
    base_aqi = {"Delhi":370,"Mumbai":110,"Kolkata":155,"Chennai":68,"Bengaluru":82,
                "Hyderabad":98,"Ahmedabad":142,"Pune":85,"Jaipur":168,"Lucknow":192,
                "Patna":210,"Bhopal":118,"Nagpur":132,"Visakhapatnam":62,"Coimbatore":28}.get(city_name, 100)
    
    records = []
    for i in range(days):
        date = datetime.date.today() - datetime.timedelta(days=days-i)
        seasonal = np.sin(date.timetuple().tm_yday / 365 * 2 * np.pi) * 20
        noise = np.random.normal(0, 15)
        aqi = max(5, int(base_aqi + seasonal + noise))
        records.append({
            "date": date.isoformat(),
            "city": city_name,
            "parameter": "pm25",
            "value": round(aqi * 0.43, 1),  # PM2.5 ≈ AQI × 0.43 (approx)
            "aqi_estimate": aqi,
            "unit": "µg/m³",
            "source": "OpenAQ (simulated)"
        })
    return records


def simulate_openweather_response(city_name: str, days: int = 30) -> list[dict]:
    """
    Simulates OpenWeather historical API response.
    
    Real API call:
        GET https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={KEY}&units=metric
        For history: https://history.openweathermap.org/data/2.5/history/city
    """
    np.random.seed(hash(city_name + "weather") % 2**32)
    base_temp = {"Delhi":36,"Mumbai":32,"Kolkata":34,"Chennai":34,"Bengaluru":28,
                 "Hyderabad":34,"Ahmedabad":40,"Pune":31,"Jaipur":42,"Lucknow":36,
                 "Patna":35,"Bhopal":37,"Nagpur":39,"Visakhapatnam":33,"Coimbatore":27}.get(city_name, 33)
    base_humidity = {"Delhi":42,"Mumbai":78,"Kolkata":82,"Chennai":75,"Bengaluru":65,
                     "Hyderabad":58,"Ahmedabad":32,"Pune":62,"Jaipur":28,"Lucknow":52,
                     "Patna":64,"Bhopal":44,"Nagpur":40,"Visakhapatnam":72,"Coimbatore":70}.get(city_name, 60)
    
    records = []
    for i in range(days):
        date = datetime.date.today() - datetime.timedelta(days=days-i)
        seasonal_temp = np.sin(date.timetuple().tm_yday / 365 * 2 * np.pi) * 5
        records.append({
            "date": date.isoformat(),
            "city": city_name,
            "temp": round(base_temp + seasonal_temp + np.random.normal(0, 2), 1),
            "feels_like": round(base_temp + seasonal_temp + np.random.normal(1, 2), 1),
            "temp_min": round(base_temp + seasonal_temp - 5 + np.random.normal(0, 1), 1),
            "temp_max": round(base_temp + seasonal_temp + 5 + np.random.normal(0, 1), 1),
            "humidity": max(10, min(100, int(base_humidity + np.random.normal(0, 8)))),
            "pressure": int(1010 + np.random.normal(0, 5)),
            "wind_speed": max(0, round(12 + np.random.normal(0, 4), 1)),
            "rainfall": max(0, round(np.random.exponential(5), 1)),
            "source": "OpenWeather (simulated)"
        })
    return records


def simulate_imd_rainfall(city_name: str, days: int = 30) -> list[dict]:
    """
    Simulates IMD (Indian Meteorological Department) rainfall data.
    
    Real IMD datasets:
        https://mausam.imd.gov.in/imd_latest/contents/rainfall.php
        https://data.gov.in/search?title=rainfall (India Open Government Data)
    """
    np.random.seed(hash(city_name + "imd") % 2**32)
    base_rain = {"Delhi":4,"Mumbai":45,"Kolkata":62,"Chennai":38,"Bengaluru":28,
                 "Hyderabad":18,"Ahmedabad":8,"Pune":32,"Jaipur":2,"Lucknow":12,
                 "Patna":22,"Bhopal":15,"Nagpur":12,"Visakhapatnam":35,"Coimbatore":42}.get(city_name, 20)
    
    records = []
    for i in range(days):
        date = datetime.date.today() - datetime.timedelta(days=days-i)
        # Monsoon seasonality (June–September)
        month = date.month
        monsoon_factor = 1.0 + (3.0 if 6 <= month <= 9 else -0.3)
        rain = max(0, np.random.exponential(base_rain * monsoon_factor * 0.3))
        records.append({
            "date": date.isoformat(),
            "city": city_name,
            "rainfall_mm": round(rain, 1),
            "imd_normal": round(base_rain * monsoon_factor * 0.3, 1),
            "departure_pct": round((rain - base_rain) / base_rain * 100, 1) if base_rain > 0 else 0,
            "source": "IMD (simulated)"
        })
    return records


# ─────────────────────────────────────────────────────────────
# ML MODEL — Random Forest Temperature Predictor
# ─────────────────────────────────────────────────────────────

class TemperaturePredictionModel:
    """
    Random Forest / Linear Regression model to predict next-24h temperature.
    
    Features:
        - temperature (°C)
        - humidity (%)
        - pressure (hPa)
        - wind_speed (km/h)
    
    Target:
        - next_day_temperature (°C)
    
    Training Data:
        - 365 days of historical weather (OpenWeather historical API)
    """
    
    def __init__(self, city_name: str, model_type: str = "random_forest"):
        self.city_name = city_name
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.model = None
        self.metrics = {}
        self._train()
    
    def _generate_training_data(self) -> pd.DataFrame:
        """Generate 365 days of historical training data."""
        weather_data = simulate_openweather_response(self.city_name, days=365)
        df = pd.DataFrame(weather_data)
        # Create next-day temperature target
        df = df.sort_values('date').reset_index(drop=True)
        df['next_day_temp'] = df['temp'].shift(-1)
        df = df.dropna()
        return df
    
    def _train(self):
        """
        Training Pipeline:
        1. Load historical weather data
        2. Create feature matrix [temp, humidity, pressure, wind_speed]
        3. Split into 80/20 train/test
        4. Scale features
        5. Train Random Forest or Linear Regression
        6. Evaluate on test set
        """
        print(f"\n[ML] Training model for {self.city_name}...")
        df = self._generate_training_data()
        
        # Feature engineering
        feature_cols = ['temp', 'humidity', 'pressure', 'wind_speed']
        X = df[feature_cols].values
        y = df['next_day_temp'].values
        
        # Train/test split (80/20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Model selection
        if self.model_type == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=8,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
        else:  # linear_regression
            self.model = LinearRegression()
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred_test = self.model.predict(X_test_scaled)
        self.metrics = {
            "r2_score": round(r2_score(y_test, y_pred_test), 4),
            "mae": round(mean_absolute_error(y_test, y_pred_test), 2),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "model_type": self.model_type,
            "features": feature_cols
        }
        
        # Feature importances (RF only)
        if self.model_type == "random_forest":
            importances = self.model.feature_importances_
            self.metrics["feature_importance"] = {
                col: round(float(imp), 4) 
                for col, imp in zip(feature_cols, importances)
            }
        
        print(f"  → R² = {self.metrics['r2_score']:.4f} | MAE = {self.metrics['mae']:.2f}°C")
    
    def predict(self, current_weather: dict) -> dict:
        """
        Predict next 24h temperature.
        
        Args:
            current_weather: {temp, humidity, pressure, wind_speed}
        
        Returns:
            {predicted_temp, trend, confidence, model_metrics}
        
        Example output:
            "Tomorrow expected temperature in Delhi: 36°C"
        """
        features = np.array([[
            current_weather.get('temp', 30),
            current_weather.get('humidity', 60),
            current_weather.get('pressure', 1010),
            current_weather.get('wind_speed', 10)
        ]])
        features_scaled = self.scaler.transform(features)
        predicted_temp = float(self.model.predict(features_scaled)[0])
        
        current_temp = current_weather.get('temp', 30)
        delta = predicted_temp - current_temp
        
        if delta > 1.5:
            trend = "warming"
            trend_desc = f"↑ +{delta:.1f}°C warmer than today"
        elif delta < -1.5:
            trend = "cooling"
            trend_desc = f"↓ {delta:.1f}°C cooler than today"
        else:
            trend = "stable"
            trend_desc = "〰 Temperatures stable"
        
        return {
            "city": self.city_name,
            "prediction": f"Tomorrow expected temperature in {self.city_name}: {predicted_temp:.1f}°C",
            "predicted_temp": round(predicted_temp, 1),
            "current_temp": current_temp,
            "delta": round(delta, 1),
            "trend": trend,
            "trend_description": trend_desc,
            "confidence_r2": self.metrics.get("r2_score", 0),
            "mae_celsius": self.metrics.get("mae", 0),
            "model_metrics": self.metrics
        }


# ─────────────────────────────────────────────────────────────
# ALERT SYSTEM
# ─────────────────────────────────────────────────────────────

ALERT_THRESHOLDS = {
    "aqi_hazardous":      300,   # WHO: 300+ is Hazardous
    "aqi_unhealthy":      150,   # WHO: 150+ Unhealthy for all
    "temp_heatwave":      40.0,  # IMD heatwave threshold
    "temp_severe_heat":   45.0,  # Severe heatwave
    "rainfall_deficit":  -30.0,  # 30% below normal = drought warning
    "rainfall_excess":   200.0,  # 200mm/day = flood warning
}

def generate_alerts(city_name: str, current_data: dict) -> list[dict]:
    """
    Generate alerts if environmental thresholds are exceeded.
    Stores in-memory (replace with DB in production).
    """
    alerts = []
    timestamp = datetime.datetime.now().isoformat()
    
    aqi = current_data.get("aqi", 0)
    temp = current_data.get("temp", 0)
    rain_pct = current_data.get("rainfall_departure_pct", 0)
    
    if aqi >= ALERT_THRESHOLDS["aqi_hazardous"]:
        alerts.append({
            "id": f"{city_name}_aqi_hazardous_{timestamp[:10]}",
            "city": city_name,
            "type": "AIR_QUALITY",
            "severity": "CRITICAL",
            "title": f"Hazardous Air Quality in {city_name}",
            "message": f"AQI {aqi} exceeds hazardous threshold ({ALERT_THRESHOLDS['aqi_hazardous']}). "
                      f"PM2.5 approximately {aqi*0.43:.0f} µg/m³ — WHO annual limit is 5 µg/m³.",
            "threshold": f"AQI > {ALERT_THRESHOLDS['aqi_hazardous']}",
            "value": aqi,
            "action": "Health advisory: Avoid outdoor activities. Use N95 masks. Keep windows closed.",
            "timestamp": timestamp
        })
    elif aqi >= ALERT_THRESHOLDS["aqi_unhealthy"]:
        alerts.append({
            "id": f"{city_name}_aqi_unhealthy_{timestamp[:10]}",
            "city": city_name,
            "type": "AIR_QUALITY",
            "severity": "HIGH",
            "title": f"Unhealthy Air Quality in {city_name}",
            "message": f"AQI {aqi} exceeds unhealthy threshold. Sensitive groups at risk.",
            "threshold": f"AQI > {ALERT_THRESHOLDS['aqi_unhealthy']}",
            "value": aqi,
            "action": "Limit outdoor exertion. Wear mask. Monitor symptoms.",
            "timestamp": timestamp
        })
    
    if temp >= ALERT_THRESHOLDS["temp_severe_heat"]:
        alerts.append({
            "id": f"{city_name}_heat_severe_{timestamp[:10]}",
            "city": city_name,
            "type": "TEMPERATURE",
            "severity": "CRITICAL",
            "title": f"Severe Heatwave in {city_name}",
            "message": f"Temperature {temp}°C — Severe heatwave. Heat stroke risk extreme.",
            "threshold": f"Temp ≥ {ALERT_THRESHOLDS['temp_severe_heat']}°C",
            "value": temp,
            "action": "Stay indoors. Hydrate. Avoid outdoor activity 10am–5pm.",
            "timestamp": timestamp
        })
    elif temp >= ALERT_THRESHOLDS["temp_heatwave"]:
        alerts.append({
            "id": f"{city_name}_heat_{timestamp[:10]}",
            "city": city_name,
            "type": "TEMPERATURE",
            "severity": "HIGH",
            "title": f"Heatwave Conditions in {city_name}",
            "message": f"Temperature {temp}°C meets IMD heatwave definition (≥40°C).",
            "threshold": f"Temp ≥ {ALERT_THRESHOLDS['temp_heatwave']}°C",
            "value": temp,
            "action": "Limit outdoor exposure. Ensure adequate water intake.",
            "timestamp": timestamp
        })
    
    if rain_pct <= ALERT_THRESHOLDS["rainfall_deficit"]:
        alerts.append({
            "id": f"{city_name}_rain_deficit_{timestamp[:10]}",
            "city": city_name,
            "type": "RAINFALL",
            "severity": "MODERATE",
            "title": f"Rainfall Deficit in {city_name}",
            "message": f"Rainfall {abs(rain_pct):.0f}% below IMD normal. Drought conditions developing.",
            "threshold": f"Rainfall departure < {ALERT_THRESHOLDS['rainfall_deficit']}%",
            "value": rain_pct,
            "action": "Conserve water. Monitor reservoir levels. Agricultural advisory issued.",
            "timestamp": timestamp
        })
    
    return alerts


# ─────────────────────────────────────────────────────────────
# MAIN ANALYSIS PIPELINE
# ─────────────────────────────────────────────────────────────

def run_india_analysis():
    """
    Full analysis pipeline for all Indian cities.
    
    Steps:
    1. Fetch data from OpenAQ + OpenWeather + IMD
    2. Process and detect anomalies
    3. Train ML model on historical data
    4. Generate 24h temperature predictions
    5. Trigger alert system
    6. Output dashboard-ready JSON
    """
    print("=" * 60)
    print("EcoLens India — Environmental Intelligence Analysis")
    print("=" * 60)
    
    results = {}
    all_alerts = []
    
    cities_to_analyze = ["Delhi", "Mumbai", "Chennai", "Bengaluru", "Jaipur", "Kolkata"]
    
    for city_name in cities_to_analyze:
        print(f"\n[DATA] Fetching data for {city_name}...")
        
        # 1. Fetch all data sources
        aq_data   = simulate_openaq_response(city_name, days=30)
        wx_data   = simulate_openweather_response(city_name, days=30)
        rain_data = simulate_imd_rainfall(city_name, days=30)
        
        # 2. Compute current conditions
        current_wx   = wx_data[-1]
        current_aq   = aq_data[-1]
        current_rain = rain_data[-1]
        
        avg_aqi     = np.mean([r['aqi_estimate'] for r in aq_data[-7:]])
        avg_temp    = np.mean([r['temp'] for r in wx_data[-7:]])
        total_rain  = np.sum([r['rainfall_mm'] for r in rain_data[-30:]])
        rain_normal = np.sum([r['imd_normal'] for r in rain_data[-30:]])
        rain_depart = ((total_rain - rain_normal) / rain_normal * 100) if rain_normal > 0 else 0
        
        print(f"  AQI (7d avg): {avg_aqi:.0f} | Temp: {current_wx['temp']}°C | Rain (30d): {total_rain:.1f}mm")
        
        # 3. ML Prediction
        model = TemperaturePredictionModel(city_name, model_type="random_forest")
        prediction = model.predict({
            'temp': current_wx['temp'],
            'humidity': current_wx['humidity'],
            'pressure': current_wx['pressure'],
            'wind_speed': current_wx['wind_speed']
        })
        print(f"  → {prediction['prediction']}")
        
        # 4. Generate alerts
        city_alerts = generate_alerts(city_name, {
            'aqi': current_aq['aqi_estimate'],
            'temp': current_wx['temp'],
            'rainfall_departure_pct': rain_depart
        })
        all_alerts.extend(city_alerts)
        
        results[city_name] = {
            "current": {
                "aqi": current_aq['aqi_estimate'],
                "pm25": current_aq['value'],
                "temp": current_wx['temp'],
                "humidity": current_wx['humidity'],
                "pressure": current_wx['pressure'],
                "wind_speed": current_wx['wind_speed'],
                "rainfall_30d": round(total_rain, 1),
                "rainfall_departure_pct": round(rain_depart, 1)
            },
            "averages": {
                "aqi_7d": round(avg_aqi, 1),
                "temp_7d": round(avg_temp, 1)
            },
            "prediction": prediction,
            "alerts": city_alerts,
            "data_sources": {
                "air_quality": "OpenAQ API",
                "weather": "OpenWeather API",
                "rainfall": "IMD Open Data"
            }
        }
    
    # ─────────────────────────────────────────────────────
    # SUMMARY OUTPUT
    # ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)
    
    for city, data in results.items():
        pred = data["prediction"]
        curr = data["current"]
        print(f"\n{'─'*40}")
        print(f"  {city} ({data['data_sources']['weather']})")
        print(f"  AQI:       {curr['aqi']} | PM2.5: {curr['pm25']} µg/m³")
        print(f"  Temp:      {curr['temp']}°C | Humidity: {curr['humidity']}%")
        print(f"  Pressure:  {curr['pressure']} hPa | Wind: {curr['wind_speed']} km/h")
        print(f"  Rainfall:  {curr['rainfall_30d']} mm/30d ({curr['rainfall_departure_pct']:+.0f}% vs IMD normal)")
        print(f"  Prediction:{pred['prediction']}")
        print(f"  Trend:     {pred['trend']} ({pred['trend_description']})")
        print(f"  Model R²:  {pred['confidence_r2']:.4f} | MAE: {pred['mae_celsius']:.2f}°C")
        if data["alerts"]:
            print(f"  ⚠ ALERTS:  {len(data['alerts'])} active")
            for alert in data["alerts"]:
                print(f"    [{alert['severity']}] {alert['title']}")
    
    print(f"\n{'─'*40}")
    print(f"Total alerts generated: {len(all_alerts)}")
    print(f"Critical: {sum(1 for a in all_alerts if a['severity']=='CRITICAL')}")
    print(f"High:     {sum(1 for a in all_alerts if a['severity']=='HIGH')}")
    print(f"Moderate: {sum(1 for a in all_alerts if a['severity']=='MODERATE')}")
    
    # Save results to JSON
    output = {
        "generated_at": datetime.datetime.now().isoformat(),
        "model": "RandomForestRegressor (scikit-learn)",
        "features": ["temperature", "humidity", "pressure", "wind_speed"],
        "target": "next_24h_temperature",
        "cities": results,
        "all_alerts": all_alerts
    }
    
    with open("ecolens_output.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\n[✓] Results saved to ecolens_output.json")
    
    return output


# ─────────────────────────────────────────────────────────────
# FLASK API ROUTES (uncomment when flask is available)
# ─────────────────────────────────────────────────────────────
"""
To enable the REST API, uncomment below and run with:
    pip install flask flask-cors
    python ecolens_backend.py

from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

@app.route('/api/cities', methods=['GET'])
def get_cities():
    return jsonify(list(INDIA_CITIES.keys()))

@app.route('/api/data/<city>', methods=['GET'])
def get_city_data(city):
    days = int(request.args.get('days', 30))
    aq   = simulate_openaq_response(city, days)
    wx   = simulate_openweather_response(city, days)
    rain = simulate_imd_rainfall(city, days)
    return jsonify({"air_quality": aq, "weather": wx, "rainfall": rain})

@app.route('/api/predict/<city>', methods=['GET'])
def predict_city(city):
    wx_data = simulate_openweather_response(city, days=30)
    current = wx_data[-1]
    model   = TemperaturePredictionModel(city, model_type="random_forest")
    result  = model.predict(current)
    return jsonify(result)

@app.route('/api/alerts', methods=['GET'])
def get_all_alerts():
    alerts = []
    for city in INDIA_CITIES:
        wx   = simulate_openweather_response(city, 1)
        aq   = simulate_openaq_response(city, 1)
        rain = simulate_imd_rainfall(city, 1)
        data = {
            'aqi': aq[0]['aqi_estimate'],
            'temp': wx[0]['temp'],
            'rainfall_departure_pct': rain[0]['departure_pct']
        }
        alerts.extend(generate_alerts(city, data))
    return jsonify(alerts)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
"""

if __name__ == "__main__":
    results = run_india_analysis()
