import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

merged = pd.read_csv(BASE_DIR / "../processed/merged.csv")
participants = pd.read_csv(BASE_DIR / "../processed/participants_trunc.csv")
stats= pd.read_csv(BASE_DIR / "../processed/stats_trunc.csv")
champs = pd.read_csv(BASE_DIR / "../raw/champs.csv")
final_df = pd.read_csv(BASE_DIR / "../processed/final.csv")

# ====== Check that all champion IDs map to a champion name ======
'''Looking for champion ids in merged.csv that do not map to champion 
names in champs.csv.'''

# Map IDs to names
champ_map = dict(zip(champs["id"], champs["name"]))

# Get all unique champion IDs from dataset
dataset_ids = set(merged["championid"].unique())

# Get all IDs that exist in your mapping
map_ids = set(champ_map.keys())

# Find missing IDs
missing_ids = dataset_ids - map_ids

print("Missing Champion IDs:", missing_ids) # expect: set()
print("Number of missing Champion IDs:", len(missing_ids)) # expect: 0

# ====== Ensure Correct Data Build ======
'''Check that all rows in raw data have rows in merged/truncated data.
Check for incomplete matches.'''

#Check for missing ids
missing_from_stats = set(merged["id"]) - set(stats["id"])
missing_from_participants = set(merged["id"]) - set(participants["id"])

print("Missing rows from stats:", len(missing_from_stats))
print("Missing rows from participants:", len(missing_from_participants))

# Check Uniqueness
print(merged["id"].nunique(), "unique merged ids")
print(participants["id"].nunique(), "unique participant ids")
print(stats["id"].nunique(), "unique stats ids")

# Check total rows
print(len(stats))
print(len(participants))
print(len(merged))

# Participant ids dropped by merge
participant_ids = set(participants["id"])
stats_ids = set(stats["id"])
merged_ids = set(merged["id"])

missing_from_merged = participant_ids - merged_ids

print("Participant IDs missing from merged:", len(missing_from_merged))
print(sorted(list(missing_from_merged)))

# Stats ids dropped from merge
stats_missing_from_merged = stats_ids - merged_ids

print("Stats IDs missing from merged:", len(stats_missing_from_merged))
print(sorted(list(stats_missing_from_merged))[:10])

# Incomplete match count
match_counts = merged["matchid"].value_counts()

print(match_counts.value_counts().sort_index())

# ====== Check for Ordering Bias ======
'''It is possible that the raw dataset was organized so that winning team is listed 
first and losing second, or vice versa. We need to check for this so we can adjust 
if necessary.'''

print(
    final_df["winner"].value_counts(normalize=True)
) # expect: neither team more tha 5% away from 50%

print(f"Final dataset shape: {final_df.shape}")
print(f"Matches retained: {len(final_df):,}")
print("Winner distribution:")
print(final_df["winner"].value_counts().sort_index())