import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv("dataset.csv")

# ------- FIX RATING -------
df['rating'] = df['rating'].replace('--', np.nan)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')

# ------- FIX COST (₹, commas, spaces) -------
df['cost'] = df['cost'].astype(str)
df['cost'] = df['cost'].str.replace('₹', '', regex=False)
df['cost'] = df['cost'].str.replace(',', '', regex=False)
df['cost'] = df['cost'].str.strip()
df['cost'] = pd.to_numeric(df['cost'], errors='coerce')

# ------- FIX RATING_COUNT (e.g. "50+ ratings") -------
df['rating_count'] = df['rating_count'].astype(str)
df['rating_count'] = df['rating_count'].str.replace('+', '', regex=False)
df['rating_count'] = df['rating_count'].str.replace(' ratings', '', regex=False)
df['rating_count'] = df['rating_count'].str.replace(' rating', '', regex=False)
df['rating_count'] = df['rating_count'].str.strip()
df['rating_count'] = pd.to_numeric(df['rating_count'], errors='coerce')

# Drop rows where any key numeric column is invalid
df = df.dropna(subset=['rating', 'cost', 'rating_count'])

# Remove duplicates & any remaining NaNs
df = df.drop_duplicates()
df = df.dropna()
df = df.reset_index(drop=True)

df.to_csv("cleaned_data.csv", index=False)

print(" cleaned_data.csv created successfully after fixing rating, cost & rating_count!")
