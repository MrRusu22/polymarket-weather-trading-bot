import pandas as pd
import requests
import time

def get_historical_data(lat, lon, name):
    print(f"Fetching data for {name}...")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2018-01-01",
        "end_date": "2025-12-31",
        "daily": ["temperature_2m_max", "shortwave_radiation_sum"],
        "hourly": ["surface_pressure", "direct_normal_irradiance"],
        "timezone": "GMT"
    }
    r = requests.get(url, params=params).json()
    
    # Process Hourly to Daily
    hourly = pd.DataFrame(r['hourly'])
    hourly['time'] = pd.to_datetime(hourly['time'])
    hourly_daily = hourly.resample('D', on='time').agg({
        'surface_pressure': 'mean',
        'direct_normal_irradiance': 'sum'
    }).reset_index()
    
    # Calculate Pressure Velocity (Change over last 24h as a proxy for 6h)
    hourly_daily['pressure_velocity'] = hourly_daily['surface_pressure'].diff()

    # Process Daily
    daily = pd.DataFrame(r['daily'])
    daily['time'] = pd.to_datetime(daily['time'])
    
    # Merge
    final = pd.merge(daily, hourly_daily, on='time')
    return final

# 1. Fetch EGLC and Heathrow
eglc = get_historical_data(51.5048, 0.0495, "EGLC")
egll = get_historical_data(51.4700, -0.4543, "Heathrow")

# 2. Create the V4 Master
v4 = eglc.copy()
v4['spatial_bias'] = eglc['temperature_2m_max'] - egll['temperature_2m_max']

# 3. Clean up and rename to match your V3 structure
v4.rename(columns={'time': 'date', 'temperature_2m_max': 'tmax'}, inplace=True)

# 4. Save
v4.to_csv("eglc_master_v4.csv", index=False)
print("✅ eglc_master_v4.csv created with all 4 new features!")