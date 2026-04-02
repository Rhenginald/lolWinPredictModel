import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent

def get_train_test_data():
    # load
    df = pd.read_csv(BASE_DIR / "../dataset/processed/final.csv")

    # validate labels
    if not set(df["winner"].unique()).issubset({0, 1}):
        raise ValueError("winner column must contain only 0 (Blue) and 1 (Red)")

    df["winner"] = df["winner"].astype(int)

    X = df.drop(columns=["winner"])
    y = df["winner"]

    return train_test_split(X, y, test_size=0.2, random_state=42)