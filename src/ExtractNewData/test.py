import pandas as pd

# Load both files
df_old = pd.read_csv("eglc_master_v3.csv")
df_new = pd.read_csv("eglc_master_v4.csv")

print("--- Columns in V3 ---")
print(df_old.columns.tolist())

print("\n--- Columns in the NEW features ---")
print(df_new.columns.tolist())