
from pathlib import Path
import pandas as pd

folder = Path("data/processed")

for file in folder.glob("*.csv"):

    print("\n" + "=" * 55)
    print("FILE:", file.name)
    print("=" * 55)

    df = pd.read_csv(file)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nLabels:")
    print(df["label"].value_counts())

    print("\nMissing messages:", df["message"].isna().sum())

    print("\nSample messages:")
    print(df["message"].head(3).to_string(index=False))
