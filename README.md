# League of Legends Match Outcome Predictor

## Project Overview

This project implements a machine learning system that predicts the outcome of a League of Legends match based on champion selections.

Given the champions selected for both teams, the model estimates win probabilities and predicts the likely winner. The system includes a full data preprocessing pipeline, a trained classification model, and an interactive command-line interface for generating predictions.

The goal of this project is to explore how much predictive signal exists in champion select alone, without access to player skill, rankings, or in-game performance data.

---

## Key Features

* Role-based feature engineering (Top, Jungle, Mid, ADC, Support)
* End-to-end ML pipeline (raw data → processed dataset → trained model)
* Interactive prediction tool with input validation and error handling
* Support for unseen champions with controlled override behavior
* Reproducible training and inference workflow

---

## Data Pipeline

The original dataset consists of one row per player. A custom preprocessing pipeline was developed to transform this into a match-level dataset.

Key steps:

* Selected relevant columns (champion selections and match outcomes)
* Merged multiple raw datasets into a unified structure
* Converted champion IDs into human-readable names
* Grouped player-level data into match-level records
* Assigned champions to explicit roles (Top, Jungle, Mid, ADC, Support)
* Validated that each team contains exactly one of each role
* Removed incomplete or invalid matches
* Randomly swapped team sides (~50% of matches) to reduce ordering bias

The final dataset contains one row per match with role-aligned champion features and a binary outcome label.

---

## Feature Engineering

A major improvement in this project was the transition from unordered team compositions to **role-based features**.

### Before

* Champions were stored in arbitrary order (e.g., `team1champ1`)
* No guarantee of role consistency
* Reduced interpretability

### After

* Champions are assigned to specific roles:

  * `blue_top`, `blue_jungle`, `blue_mid`, `blue_adc`, `blue_support`
  * `red_top`, `red_jungle`, `red_mid`, `red_adc`, `red_support`
* Features reflect actual in-game structure
* Improves interpretability and model reasoning

### Observed Impact

Introducing role-based features resulted in:

* Increased accuracy and precision
* Decreased recall due to higher feature specificity
* Slight decrease in F1 score

This reflects a tradeoff where the model becomes more selective and less reliant on broad generalizations.

---

## Model & Results

A Random Forest Classifier was used to model the relationship between champion compositions and match outcomes.

* Categorical features were one-hot encoded
* Data was split into training and testing sets (80/20)
* Performance evaluated using accuracy, precision, recall, and F1 score

### Typical Results

* Accuracy: ~54%
* Precision: ~54%
* Recall: ~53%
* F1 Score: ~54%

The model performs slightly above random baseline, which reflects the limited predictive signal available from champion select alone without player or match context.

### Interpretation

Champion selection alone provides limited predictive power. Important factors such as player skill, coordination, and in-game decision-making are not included, which constrains model performance.

---

## How to Run

### 1. Install dependencies

```bash
pip install pandas scikit-learn numpy joblib
```

### 2. (Optional) Preprocess data

```bash
python dataset/scripts/preprocessing.py
```

### 3. (Optional) Train model

```bash
python model/train_model.py
```

### 4. Run prediction tool

```bash
python predict.py
```

---

## Example Usage

### Full Match Prediction

```
Enter Blue Top: Garen
Enter Blue Jungle: Lee Sin
Enter Blue Mid: Ahri
Enter Blue ADC: Jinx
Enter Blue Support: Thresh

Enter Red Top: Darius
Enter Red Jungle: Warwick
Enter Red Mid: Syndra
Enter Red ADC: Caitlyn
Enter Red Support: Karma
```

Output:

```
Predicted Winner: Blue
Blue Win Probability: 61.23%
Red Win Probability: 38.77%
```

---

## Input Validation

The prediction tool includes several validation features:

* Case-insensitive champion name matching
* Fuzzy matching with suggestions for misspelled inputs
* Detection of duplicate champions in a draft
* Warnings for champions not present in training data, with optional override

Unseen champions are handled by treating them as unknown features, which may reduce prediction reliability.

---

## Limitations

* The dataset is outdated and does not reflect the current game meta
* Champion selection alone is a weak predictor of match outcomes
* Player skill, rank, and in-game performance are not included
* Unseen champions or role combinations are encoded as zero values
* Feature space is high-dimensional and sparse due to one-hot encoding
* Single-team prediction mode is less reliable because the model was trained on full match data

---

## Future Improvements

* Integrate live match data using the Riot API
* Incorporate player rank or MMR data
* Add role-based matchup features (e.g., top vs top)
* Include patch/version awareness
* Explore alternative models or feature representations

---

## Notes

This project was originally developed as part of an academic course, but has been extended and refined to reflect real-world machine learning practices, including improved feature engineering, validation, and usability.
