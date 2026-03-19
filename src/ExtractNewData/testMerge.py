import pandas as pd

# 1. Load V3 (Semicolon) and V4_Raw (Comma)
df_old = pd.read_csv("eglc_master_v3.csv", sep=';')
df_new = pd.read_csv("eglc_master_v4.csv")

# 2. Standardize column names
df_old.columns = [c.lower().strip() for c in df_old.columns]
df_new.columns = [c.lower().strip() for c in df_new.columns]

# 3. Convert Dates (European Format: 01.02.2018)
df_old['date'] = pd.to_datetime(df_old['date'], dayfirst=True, format='mixed').dt.normalize()
df_new['date'] = pd.to_datetime(df_new['date'], dayfirst=True, format='mixed').dt.normalize()

# 4. Corrected Column Selection (Added 'surface_pressure')
new_cols = [
    'date', 
    'shortwave_radiation_sum', 
    'direct_normal_irradiance', 
    'pressure_velocity', 
    'spatial_bias',
    'surface_pressure'  # <--- This was missing!
]

# 5. Merge
df_final = pd.merge(df_old, df_new[new_cols], on='date', how='left')

# 6. Safety Fill & Save
df_final = df_final.ffill().bfill()
df_final.to_csv("eglc_master_v4_new.csv", index=False)

print("\n🚀 DONE! Master V4 created with ALL features.")
print(f"Total Columns: {len(df_final.columns)}")
print("Verification: Surface Pressure included?", 'surface_pressure' in df_final.columns)