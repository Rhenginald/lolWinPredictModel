import pandas as pd
import joblib
import difflib
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ====== Load Artifacts ======
'''Load the trained model, saved feature column structure, and champion reference data.'''

model = joblib.load(BASE_DIR / "model/best_model.pkl")
feature_columns = joblib.load(BASE_DIR / "model/feature_columns.pkl")

# Optional broader champion reference list from raw data
champs_df = pd.read_csv(BASE_DIR / "dataset/raw/champs.csv")
all_real_champions = set(champs_df["name"].astype(str))

# ====== Champion Name Utilities ======
'''Support flexible user input while preserving the exact names expected by the model.'''

ROLE_PREFIXES = {
    "blue_top_",
    "blue_jungle_",
    "blue_mid_",
    "blue_adc_",
    "blue_support_",
    "red_top_",
    "red_jungle_",
    "red_mid_",
    "red_adc_",
    "red_support_",
}

def canonicalize(text: str) -> str:
    """Normalize text for forgiving champion-name comparison."""
    return re.sub(r"[^a-z0-9]", "", text.lower())

def extract_known_champions_from_features(columns) -> set[str]:
    """Extract champion names that actually appeared in training features."""
    known = set()
    for col in columns:
        for prefix in ROLE_PREFIXES:
            if col.startswith(prefix):
                known.add(col[len(prefix):])
                break
    return known

known_model_champions = extract_known_champions_from_features(feature_columns)

# Canonical lookup maps
real_champion_lookup = {canonicalize(name): name for name in all_real_champions}
known_model_lookup = {canonicalize(name): name for name in known_model_champions}

def get_close_suggestions(user_text: str, choices_map: dict[str, str], n=3) -> list[str]:
    """Return close champion-name suggestions based on normalized input."""
    key = canonicalize(user_text)
    close_keys = difflib.get_close_matches(key, choices_map.keys(), n=n, cutoff=0.65)
    return [choices_map[k] for k in close_keys]

def prompt_override(champion_text: str, message: str) -> str:
    """
    Handle invalid or unseen champion input.
    Returns the champion text if user chooses to proceed anyway,
    or loops until they re-enter a value.
    """
    print(f"\nWarning: {message}")
    while True:
        choice = input("Type R to re-enter, or P to proceed anyway. Champion will be treated as unknown: ").strip().upper()
        if choice == "R":
            return ""
        if choice == "P":
            print(f"Proceeding with unseen/unsupported champion: {champion_text}")
            print("Prediction may be less reliable.\n")
            return champion_text
        print("Invalid choice. Please enter R or P.")

def validate_no_duplicates(input_data: dict[str, str]) -> bool:
    """
    Ensure no champion appears more than once across the entered draft.
    Empty values are ignored.
    """
    champions = [champ for champ in input_data.values() if champ.strip()]
    return len(champions) == len(set(champions))

def collect_champion_input(prompt_text: str) -> str:
    """
    Prompt for one champion name with validation.
    Returns the final champion name to store in the input dataframe.
    """
    while True:
        raw = input(prompt_text).strip()
        normalized = canonicalize(raw)

        # Exact/normalized match to champion seen during training
        if normalized in known_model_lookup:
            return known_model_lookup[normalized]

        # Real champion, but not encountered in training
        if normalized in real_champion_lookup:
            real_name = real_champion_lookup[normalized]
            override = prompt_override(
                real_name,
                f"'{real_name}' is a real champion, but it was not encountered in training."
            )
            if override:
                return override
            continue

        # Unknown text: offer suggestions if possible
        suggestions = get_close_suggestions(raw, real_champion_lookup)
        if suggestions:
            print(f"\nChampion '{raw}' was not recognized.")
            print("Did you mean:")
            for i, suggestion in enumerate(suggestions, start=1):
                print(f"{i}. {suggestion}")
            print("0. None of these")

            selection = input("Select an option number, or press Enter to continue: ").strip()
            if selection.isdigit():
                selection = int(selection)
                if 1 <= selection <= len(suggestions):
                    chosen = suggestions[selection - 1]
                    chosen_norm = canonicalize(chosen)

                    if chosen_norm in known_model_lookup:
                        return known_model_lookup[chosen_norm]

                    override = prompt_override(
                        chosen,
                        f"'{chosen}' is recognized, but it was not encountered in training."
                    )
                    if override:
                        return override
                    continue

        # Fully unknown input
        override = prompt_override(
            raw,
            f"'{raw}' was not recognized as a champion name."
        )
        if override:
            return override


# ====== Prediction Mode ======
'''Allow the user to choose between full-match prediction
and single-team win probability estimation.'''

print("Select prediction mode:")
print("1. Full match prediction (Blue vs Red)")
print("2. Single-team win chance estimate (Blue side only)")

mode = input("Enter 1 or 2: ").strip()

if mode not in {"1", "2"}:
    print("Invalid selection. Please run the script again and enter 1 or 2.")
    raise SystemExit

# ====== Collect and Validate Input ======
'''Collect champion names by role and validate each entry immediately.'''

# ====== Collect and Validate Input ======
'''Collect champion names by role, validate each entry immediately,
and reject duplicate champions in the same draft.'''

while True:
    if mode == "1":
        input_data = {
            "blue_top": collect_champion_input("Enter Blue Top: "),
            "blue_jungle": collect_champion_input("Enter Blue Jungle: "),
            "blue_mid": collect_champion_input("Enter Blue Mid: "),
            "blue_adc": collect_champion_input("Enter Blue ADC: "),
            "blue_support": collect_champion_input("Enter Blue Support: "),
            "red_top": collect_champion_input("Enter Red Top: "),
            "red_jungle": collect_champion_input("Enter Red Jungle: "),
            "red_mid": collect_champion_input("Enter Red Mid: "),
            "red_adc": collect_champion_input("Enter Red ADC: "),
            "red_support": collect_champion_input("Enter Red Support: "),
        }

    else:
        print("\nSingle-team mode leaves the Red side unspecified.")
        print("This produces a rough estimate only and may be less reliable.\n")

        input_data = {
            "blue_top": collect_champion_input("Enter Blue Top: "),
            "blue_jungle": collect_champion_input("Enter Blue Jungle: "),
            "blue_mid": collect_champion_input("Enter Blue Mid: "),
            "blue_adc": collect_champion_input("Enter Blue ADC: "),
            "blue_support": collect_champion_input("Enter Blue Support: "),
            "red_top": "",
            "red_jungle": "",
            "red_mid": "",
            "red_adc": "",
            "red_support": "",
        }

    if validate_no_duplicates(input_data):
        break

    print("\nError: Duplicate champions detected.")
    print("Each champion may only appear once in a match.")
    print("Please re-enter the draft.\n")

input_df = pd.DataFrame([input_data])

# ====== Encode and Align Features ======
'''Transform input data to match the model's expected feature structure.'''

X_input = pd.get_dummies(input_df.astype(str))
X_input = X_input.reindex(columns=feature_columns, fill_value=0)

# ====== Prediction ======
'''Generate prediction and probability estimates.'''

# Predict class label
prediction = model.predict(X_input)[0]

# Predict class probabilities
probabilities = model.predict_proba(X_input)[0]

# Map class labels to probabilities
class_prob_map = dict(zip(model.classes_, probabilities))


# ====== Output Results ======
'''Display prediction results based on the selected mode.'''

# Adjust this mapping if your training labels use a different convention
blue_label = 0
red_label = 1

if mode == "1":
    # Interpret full match     prediction
    if prediction == blue_label:
        print("\nPredicted Winner: Blue")
    elif prediction == red_label:
        print("\nPredicted Winner: Red")
    else:
        print(f"\nPredicted Winner Label: {prediction}")

    # Display probabilities for both sides
    blue_prob = class_prob_map.get(blue_label, 0.0)
    red_prob = class_prob_map.get(red_label, 0.0)

    print(f"Blue Win Probability: {blue_prob:.2%}")
    print(f"Red Win Probability: {red_prob:.2%}")

elif mode == "2":
    # Display Blue-side estimate with unspecified opponent
    blue_prob = class_prob_map.get(blue_label, 0.0)

    print("\nSingle-Team Win Chance Estimate")
    print("Opponent champions were left unspecified.")
    print(f"Estimated Win Probability: {blue_prob:.2%}")