from fastapi import FastAPI, HTTPException
from datetime import timedelta
import os
import pandas as pd
from Weather_Service import get_today_weather

from Model import (
    predict,
    build_quintal_table,
    build_kg_table,
    build_grade_table,
    build_weather_table,
    load_price_files,
    load_weather
)

app = FastAPI(
    title="FarmBazaar Mandi Prediction API",
    version="1.0.0"
)

MODELS_DIR = "models"

df_price = load_price_files()
df_weather = load_weather()


# --------------------------------------------------
# 1️⃣ AVAILABLE MANDIS
# --------------------------------------------------
@app.get("/api/v1/mandi/available")
def available_mandis():
    mandis = []

    for f in os.listdir(MODELS_DIR):
        if f.startswith("sarimax_"):
            name = f.replace("sarimax_", "").replace(".pkl", "")
            district, market = name.split("___")
            mandis.append({
                "district": district.replace("_", " "),
                "market": market.replace("_", " ")
            })

    return {
        "status": "success",
        "count": len(mandis),
        "mandis": mandis
    }


# --------------------------------------------------
# COMMON DATE BUILDER
# --------------------------------------------------
def future_dates(days):
    start = pd.Timestamp.today().normalize() + timedelta(days=1)
    return [start + timedelta(days=i) for i in range(days)]


# --------------------------------------------------
# 2️⃣ QUINTAL TABLE
# --------------------------------------------------
@app.get("/api/v1/mandi/quintal")
def quintal_table(district: str, market: str, days: int = 7):
    dates = future_dates(days)

    raw = predict(district, market, dates, df_weather, df_price)
    table = build_quintal_table(raw)

    return {
        "district": district,
        "market": market,
        "unit": "quintal",
        "data": table.to_dict(orient="records")
    }


# --------------------------------------------------
# 3️⃣ KG TABLE
# --------------------------------------------------
@app.get("/api/v1/mandi/kg")
def kg_table(district: str, market: str, days: int = 7):
    dates = future_dates(days)

    raw = predict(district, market, dates, df_weather, df_price)
    q = build_quintal_table(raw)
    kg = build_kg_table(q, df_price, district, market)

    return {
        "district": district,
        "market": market,
        "unit": "kg",
        "data": kg.to_dict(orient="records")
    }


# --------------------------------------------------
# 4️⃣ GRADE TABLE
# --------------------------------------------------
@app.get("/api/v1/mandi/grades")
def grade_table(district: str, market: str, days: int = 7):
    dates = future_dates(days)

    raw = predict(district, market, dates, df_weather, df_price)
    q = build_quintal_table(raw)
    kg = build_kg_table(q, df_price, district, market)
    grade = build_grade_table(kg)

    return {
        "district": district,
        "market": market,
        "grades": grade.to_dict(orient="records")
    }


# --------------------------------------------------
# 5️⃣ WEATHER
# --------------------------------------------------
@app.get("/api/v1/mandi/weather")
def weather_table(district: str, market: str):

    w = get_today_weather(district)

    if not w:
        return {
            "district": district.title(),
            "market": market.title(),
            "weather": None,
            "message": "Weather data not available"
        }

    return {
        "district": district.title(),
        "market": market.title(),
        "weather": {
            "temperature_c": w.get("temperature_c"),
            "humidity_pct": w.get("humidity_pct"),
            "wind_kmph": w.get("wind_kmph")
        }
    }
