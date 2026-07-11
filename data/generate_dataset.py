"""
Rising Waters — Synthetic Flood Prediction Dataset Generator
=============================================================
Generates a realistic meteorological dataset with correlated features
to simulate flood prediction scenarios. The dataset contains ~1500 rows
with weather parameters and a binary FLOODS target.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_SAMPLES = 1500

# ── Feature Generation with Realistic Correlations ──────────────────────────

# Base climate zone factor (0 = arid, 1 = tropical)
climate_factor = np.random.beta(2, 2, N_SAMPLES)

# Annual Rainfall (mm): 600 – 3500, skewed by climate
annual_rainfall = 600 + climate_factor * 2500 + np.random.normal(0, 100, N_SAMPLES)
annual_rainfall = np.clip(annual_rainfall, 600, 3800)

# Monsoon Rainfall (mm): major seasonal contributor, correlated with annual
monsoon_rainfall = annual_rainfall * np.random.uniform(0.40, 0.60, N_SAMPLES) + np.random.normal(0, 20, N_SAMPLES)
monsoon_rainfall = np.clip(monsoon_rainfall, 100, 2500)

# Winter Rainfall (mm): smaller contribution
winter_rainfall = annual_rainfall * np.random.uniform(0.08, 0.18, N_SAMPLES) + np.random.normal(0, 10, N_SAMPLES)
winter_rainfall = np.clip(winter_rainfall, 10, 800)

# Spring Rainfall (mm): moderate contribution
spring_rainfall = annual_rainfall * np.random.uniform(0.15, 0.25, N_SAMPLES) + np.random.normal(0, 15, N_SAMPLES)
spring_rainfall = np.clip(spring_rainfall, 20, 1000)

# Cloud Cover (%): higher with more rainfall
cloud_cover = 20 + (annual_rainfall - 600) / 3200 * 55 + np.random.normal(0, 4, N_SAMPLES)
cloud_cover = np.clip(cloud_cover, 5, 100)

# Temperature (°C): inversely correlated with rainfall somewhat
temperature = 35 - climate_factor * 12 + np.random.normal(0, 2, N_SAMPLES)
temperature = np.clip(temperature, 10, 48)

# Humidity (%): correlated with rainfall and cloud cover
humidity = 30 + (annual_rainfall - 600) / 3200 * 55 + np.random.normal(0, 3, N_SAMPLES)
humidity = np.clip(humidity, 20, 100)

# River Discharge (m³/s): correlated with monsoon rainfall
river_discharge = monsoon_rainfall * np.random.uniform(1.0, 2.2, N_SAMPLES) + np.random.normal(0, 40, N_SAMPLES)
river_discharge = np.clip(river_discharge, 50, 6000)

# Water Level (m): correlated with river discharge
water_level = river_discharge / 500 + np.random.normal(0, 0.2, N_SAMPLES)
water_level = np.clip(water_level, 0.5, 15)

# Elevation (m): terrain feature — lower elevations more flood-prone
# Generate with 3 tiers: low-lying, mid, highland
elevation_tier = np.random.choice([0, 1, 2], N_SAMPLES, p=[0.3, 0.4, 0.3])
elevation = np.where(elevation_tier == 0, np.random.uniform(5, 50, N_SAMPLES),
           np.where(elevation_tier == 1, np.random.uniform(50, 200, N_SAMPLES),
                    np.random.uniform(200, 800, N_SAMPLES)))
elevation = elevation + np.random.normal(0, 8, N_SAMPLES)
elevation = np.clip(elevation, 1, 900)

# ── Target Variable: FLOODS ─────────────────────────────────────────────────
# Flood probability based on a logistic combination of risk factors

flood_score = (
    0.25 * (annual_rainfall - 600) / 3200 +       # High annual rainfall
    0.20 * (monsoon_rainfall - 100) / 2400 +       # High monsoon rainfall
    0.15 * (humidity - 20) / 80 +                   # High humidity
    0.15 * (river_discharge - 50) / 5950 +          # High river discharge
    0.10 * (water_level - 0.5) / 14.5 +             # High water level
    0.10 * (cloud_cover - 5) / 95 +                 # High cloud cover
    -0.05 * (elevation - 1) / 899                   # Low elevation = more flood risk
)

# Add minimal noise for realism (keeps dataset highly learnable)
flood_score += np.random.normal(0, 0.02, N_SAMPLES)

# Apply threshold — roughly 35% flood rate
threshold = np.percentile(flood_score, 62)
floods = np.where(flood_score >= threshold, "YES", "NO")

# ── Build DataFrame ─────────────────────────────────────────────────────────

df = pd.DataFrame({
    "AnnualRainfall": np.round(annual_rainfall, 1),
    "MonsoonRainfall": np.round(monsoon_rainfall, 1),
    "WinterRainfall": np.round(winter_rainfall, 1),
    "SpringRainfall": np.round(spring_rainfall, 1),
    "CloudCover": np.round(cloud_cover, 1),
    "Temperature": np.round(temperature, 1),
    "Humidity": np.round(humidity, 1),
    "RiverDischarge": np.round(river_discharge, 1),
    "WaterLevel": np.round(water_level, 2),
    "Elevation": np.round(elevation, 1),
    "FLOODS": floods,
})

# ── Introduce ~2% missing values for preprocessing practice ─────────────────

for col in ["CloudCover", "Temperature", "Humidity"]:
    mask = np.random.choice(N_SAMPLES, size=int(N_SAMPLES * 0.02), replace=False)
    df.loc[mask, col] = np.nan

# ── Save ────────────────────────────────────────────────────────────────────

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "floods.csv")

df.to_csv(output_path, index=False)

print(f"✅  Dataset generated: {output_path}")
print(f"    Shape: {df.shape}")
print(f"    Flood distribution:\n{df['FLOODS'].value_counts()}")
print(f"\n    Sample rows:")
print(df.head())
