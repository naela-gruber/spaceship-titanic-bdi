# Big Data Intelligence Project — Experiment Log
**Competition:** Kaggle Spaceship Titanic  
**Contributor:** Naéla  

---

## Submission 1 (`sub1`): HistGradientBoosting Baseline

* **Submission File:** `naela-hgb-baseline-sub1.csv`
* **Script:** `src/sub1_baseline.py`
* **Model Family:** Gradient Boosted Decision Trees (`HistGradientBoostingClassifier`, scikit-learn)
* **Validation Strategy:** 5-Fold Stratified Cross-Validation (`n_splits=5, shuffle=True, random_state=42`)
* **Scores:**
  * **5-Fold CV Accuracy:** `0.80812` (Fold 1: `0.80909`, Fold 2: `0.80161`, Fold 3: `0.81311`, Fold 4: `0.81530`, Fold 5: `0.80150`)
  * **Kaggle Public Leaderboard:** `0.80149`

### 1. Why I Chose This Model & Approach
* **Algorithmic Diversity Within GBDTs:** My teammates had already explored depth-wise boosting (`XGBoost`), symmetric/oblivious boosting (`CatBoost`), and non-tree architectures (`SVM`, `MLP`, `TabPFN`, `TabICL`). I selected `HistGradientBoostingClassifier` (scikit-learn's LightGBM-inspired leaf-wise histogram boosting) to establish a clean, fast, reproducible baseline without external C++ library issues on macOS.
* **Controlled Baseline Principle:** Before introducing domain-specific imputation or ensembling, I needed a leak-free reference benchmark using only minimal structural feature parsing. Locking in a fixed 5-fold split ensures that every subsequent experiment (`sub2`, `sub3`, `sub4`) can be evaluated objectively against the exact same validation baseline.

### 2. Methodology & Pipeline Decisions
* **Exploratory Data Analysis (`src/eda.py`):**
  * Verified dataset dimensions: `8,693` training passengers and `4,277` test passengers (`12,970` total).
  * Confirmed a balanced binary target (`Transported`: `50.36% True` vs. `49.64% False`), making classification accuracy an appropriate, unskewed evaluation metric.
  * Identified uniform missingness of ~2.1%–2.5% (`179–217` missing rows per column) across almost every feature (`HomePlanet`, `CryoSleep`, `Cabin`, `Destination`, `Age`, `VIP`, and all 5 amenity billing columns).
* **Minimal Feature Engineering (`src/sub1_baseline.py`):**
  * Parsed `PassengerId` (`gggg_pp`) into `Group` and computed `GroupSize` across the combined manifest (`train + test`).
  * Split `Cabin` (`deck/num/side`) into `Deck`, numeric `CabinNum`, and `Side` (`P`/`S`).
  * Aggregated the 5 luxury amenity columns (`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`) into `TotalSpend` and a binary `HasSpent` flag.
  * Applied one-hot encoding (`pd.get_dummies`) to categorical columns and left missing numerical values (`NaN`) untouched for the histogram splitter to handle natively.
* **Leakage Prevention & Inference:**
  * Trained 5 separate models strictly on each 80% training split (`learning_rate=0.05`, `max_leaf_nodes=31`, `max_iter=1000`, `early_stopping=True` with `n_iter_no_change=50`).
  * Generated final test predictions by averaging predicted probabilities across all 5 fold models before applying a `0.50` classification threshold.

### 3. Key Observations & What I Learned
* **CV vs. Public Leaderboard Gap (`0.80812` vs. `0.80149`):** A ~0.0066 drop from local CV to the public test set revealed two key limitations of a naive baseline:
  1. **Unrecovered Missing Values:** Leaving ~2% missing values unimputed forces tree splits to rely on default missing-value branches even when deterministic ship and group rules can recover exact values.
  2. **Group Splitting Across Folds:** Standard `StratifiedKFold` randomly splits individual passengers across folds, meaning members of the same travel `Group` or `Cabin` can appear in both training and validation folds—making local CV slightly optimistic compared to unseen test groups.
* **Next Step (`sub2`):** Pure structural parsing + native histogram GBDT already achieves `0.80149` (outperforming linear and basic neural baselines). For `sub2`, I will implement **deterministic domain imputation** (exploiting `CryoSleep` zero-spend constraints and shared `Group`/`Cabin`/`Deck` relationships) and measure the exact CV and leaderboard lift.