import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SAVE_CSVS = True

# ====== Isolate Features ======
'''The raw dataset includes many fields unrelated to this project.
This script keeps only the fields needed to build champion-select features
and the match winner label.'''

participants = pd.read_csv(
    BASE_DIR / "../raw/participants.csv",
    usecols=["id", "matchid", "championid", "player", "role", "position"]
)
stats1 = pd.read_csv(BASE_DIR / "../raw/stats1.csv", usecols=["id", "win"])
stats2 = pd.read_csv(BASE_DIR / "../raw/stats2.csv", usecols=["id", "win"])

stats = pd.concat([stats1, stats2], ignore_index=True)

if SAVE_CSVS:
    stats.to_csv(BASE_DIR / "../processed/stats_trunc.csv", index=False)
    participants.to_csv(BASE_DIR / "../processed/participants_trunc.csv", index=False)

# Merge participants with win labels
merged = pd.merge(participants, stats, on="id")

if SAVE_CSVS:
    merged.to_csv(BASE_DIR / "../processed/merged.csv", index=False)

# ====== Convert championid into champion name ======
'''Champion IDs are converted into readable champion names for clarity
in exported datasets and model inputs.'''

champs = pd.read_csv(BASE_DIR / "../raw/champs.csv")
champ_map = dict(zip(champs["id"], champs["name"]))

# ====== Normalize role labels ======
'''The source data stores lane/role information across both "position" and "role".
This function standardizes each player into one of the five team roles used
for feature engineering.'''

def normalize_role(position, role):
    position = str(position).upper()
    role = str(role).upper()

    if position == "TOP":
        return "top"
    if position == "JUNGLE":
        return "jungle"
    if position == "MID":
        return "mid"
    if role == "DUO_CARRY":
        return "adc"
    if role == "DUO_SUPPORT":
        return "support"

    return None

# ====== Build role-based dataset ======
'''Each row in the final dataset represents one match.
Champion selections are assigned to explicit team roles rather than
arbitrary player order.'''

required_roles = {"top", "jungle", "mid", "adc", "support"}
rows = []

for match_id, group in merged.groupby("matchid"):
    blue_team = {}
    red_team = {}

    for _, row in group.iterrows():
        std_role = normalize_role(row["position"], row["role"])
        if std_role is None:
            continue

        champ_name = champ_map.get(row["championid"], "UNKNOWN")
        player_num = row["player"]

        if player_num <= 5:
            # If duplicate role appears, invalidate by overwriting with None marker
            if std_role in blue_team:
                blue_team["__invalid__"] = True
            else:
                blue_team[std_role] = champ_name
        else:
            if std_role in red_team:
                red_team["__invalid__"] = True
            else:
                red_team[std_role] = champ_name

    # Skip invalid or incomplete matches
    if "__invalid__" in blue_team or "__invalid__" in red_team:
        continue
    if set(blue_team.keys()) != required_roles:
        continue
    if set(red_team.keys()) != required_roles:
        continue

    # Winner is taken from blue side perspective
    blue_win_values = group.loc[group["player"] <= 5, "win"].dropna().unique()
    if len(blue_win_values) == 0:
        continue

    blue_win = blue_win_values[0]
    winner = 0 if blue_win == 1 else 1

    rows.append({
        "matchid": match_id,
        "winner": winner,

        "blue_top": blue_team["top"],
        "blue_jungle": blue_team["jungle"],
        "blue_mid": blue_team["mid"],
        "blue_adc": blue_team["adc"],
        "blue_support": blue_team["support"],

        "red_top": red_team["top"],
        "red_jungle": red_team["jungle"],
        "red_mid": red_team["mid"],
        "red_adc": red_team["adc"],
        "red_support": red_team["support"],
    })

final_df = pd.DataFrame(rows)

# ====== Randomly swap teams ======
'''Randomly swapping sides helps reduce bias from always presenting
the first-listed team in the same position.'''

np.random.seed(42)

blue_cols = ["blue_top", "blue_jungle", "blue_mid", "blue_adc", "blue_support"]
red_cols = ["red_top", "red_jungle", "red_mid", "red_adc", "red_support"]

swap_mask = np.random.rand(len(final_df)) < 0.5

final_df.loc[swap_mask, blue_cols + red_cols] = final_df.loc[
    swap_mask, red_cols + blue_cols
].values

final_df.loc[swap_mask, "winner"] = final_df.loc[swap_mask, "winner"].map({1: 0, 0: 1})

# ====== Export final dataset ======
if SAVE_CSVS:
    final_df.to_csv(BASE_DIR / "../processed/final.csv", index=False)

print(final_df.head().to_string())
print(f"Final dataset shape: {final_df.shape}")
print(f"Matches retained: {len(final_df):,}")
print("Winner distribution:")
print(final_df["winner"].value_counts().sort_index())