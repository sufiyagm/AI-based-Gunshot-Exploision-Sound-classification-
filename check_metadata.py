import pandas as pd

df = pd.read_csv("data/raw/esc50/meta/esc50.csv")

print("Metadata columns:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())

print("\nDataset information:")
print(df.info())