import pandas as pd

# Load ESC-50 metadata
df = pd.read_csv("data/raw/esc50/meta/esc50.csv")

# Display all available sound categories
print("\nAvailable Sound Categories:\n")

print(df["category"].value_counts())

# Display total recordings
print("\nTotal audio recordings:", len(df))

# Display unique categories
print("\nTotal categories:", df["category"].nunique())