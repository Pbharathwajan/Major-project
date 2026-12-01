import pandas as pd

try:
    df = pd.read_csv('data/data.csv')  # run from repo root
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist()[:10], "...", df.columns.tolist()[-5:])
    print("Target distribution:")
    print(df['y'].value_counts().sort_index())
    print("Missing values:", df.isnull().sum().sum())
    print("Data types:", df.dtypes.unique())
except Exception as e:
    print(f"Error reading csv: {e}")
