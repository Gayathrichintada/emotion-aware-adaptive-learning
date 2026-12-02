
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

def inspect_csv(path):
    print("\n" + "=" * 60)
    print("FILE:", path.name)
    print("=" * 60)

    if not path.exists():
        print("File not found:", path)
        return

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    # Show label distribution when a likely label column exists.
    for column in ["label", "emotion", "labels"]:
        if column in df.columns:
            print(f"\nValues in '{column}':")
            print(df[column].value_counts(dropna=False).head(30))
            break

# Inspect the DAIR-AI dataset
for filename in [
    "dair_train.csv",
    "dair_validation.csv",
    "dair_test.csv",
]:
    inspect_csv(BASE_DIR / filename)

# Inspect GoEmotions files if copied into the project folder
for filename in [
    "goemotions_1.csv",
    "goemotions_2.csv",
    "goemotions_3.csv",
]:
    inspect_csv(BASE_DIR / filename)