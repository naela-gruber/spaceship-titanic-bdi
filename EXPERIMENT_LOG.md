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

---

## Submission 2 (`sub2`): Deterministic Domain Imputation & Feature Engineering

* **Submission File:** `naela-domain-fe-sub2.csv`
* **Script:** `src/sub2_domain_fe.py`
* **Model Family:** Gradient Boosted Decision Trees (`HistGradientBoostingClassifier`, identical hyperparameters & 5-fold split to `sub1`)
* **Scores:**
  * **5-Fold CV Accuracy:** `0.81019` (`+0.00207` vs. `sub1`; Folds: `0.81541`, `0.80161`, `0.80736`, `0.81530`, `0.81128`)
  * **Kaggle Public Leaderboard:** `0.80360` (`+0.00211` vs. `sub1`)

### 1. Why I Chose This Experiment
* **Controlled Ablation Design:** By holding the model architecture, hyperparameters, and 5-fold validation split constant from `sub1`, any accuracy improvement can be strictly attributed to domain-driven data cleaning and feature engineering rather than hyperparameter luck.
* **Interpretable Domain Logic vs. Black-Box Imputation:** Instead of relying on generic statistical imputation, I exploited physical and structural rules embedded in the Spaceship Titanic dataset.

### 2. Methodology & Domain Rules Implemented
* **Deterministic Missing-Value Recovery:**
  1. **`CryoSleep` & Child Zero-Spend Rule:** Passengers in `CryoSleep == True` or children (`Age <= 12`) are confined/restricted from luxury amenities, so missing billing fields were deterministically set to `0.0`. Conversely, passengers with `TotalSpend > 0` had missing `CryoSleep` flags set to `False`.
  2. **Travel `Group` & `LastName` Recovery:** Passengers sharing a `Group` (`gggg`) or `LastName` almost always originate from the same planet and share cabin sides; missing `HomePlanet`, `Side`, and `Deck` values were recovered via group/surname modes.
  3. **Deck-to-Planet Physics:** Missing `HomePlanet` values on Decks `A`, `B`, `C`, and `T` were assigned to `Europa`, while Deck `G` was assigned to `Earth`.
* **Behavioral & Group Aggregations:**
  * Applied `np.log1p()` transformations to `TotalSpend` and individual amenity columns to compress extreme right-skewness, plus relative spending shares (`Share_Spa`, `Share_RoomService`, etc.).
  * Engineered `NumAmenitiesUsed`, `IsSolo`, `IsChild`, `GroupMeanSpend`, and `GroupCryoRate`.

### 3. Key Observations & What I Learned
* **Parallel CV and Leaderboard Lift:** Both 5-fold CV (`+0.00207`) and Kaggle Public LB (`+0.00211`) increased by virtually the exact same margin, confirming that domain-driven imputation reduces noise and generalizes reliably to unseen passengers.
* **Next Step (`sub3`):** With a clean, domain-engineered feature table established, I will introduce **algorithmic diversity** by training tree-bagging models (`RandomForestClassifier` and `ExtraTreesClassifier`)—a model paradigm none of my teammates have explored—and extract feature importances for our presentation.

---

## Submission 3 (`sub3`): Tree Bagging Paradigm (Random Forest + ExtraTrees) & Feature Importance Analysis

* **Submission File:** `naela-bagging-rf-et-sub3.csv`
* **Script:** `src/sub3_bagging_models.py`
* **Model Family:** Bagged Decision Trees (`RandomForestClassifier` + `ExtraTreesClassifier`, 50/50 probability blend)
* **Scores:**
  * **Random Forest 5-Fold CV:** `0.80306`
  * **ExtraTrees 5-Fold CV:** `0.80709`
  * **Bagging Blend 5-Fold CV:** `0.80536` (Folds: `0.81196`, `0.79413`, `0.80966`, `0.81185`, `0.79919`)
  * **Kaggle Public Leaderboard:** `0.80149`

### 1. Why I Chose This Model Family
* **Untapped Model Paradigm on Our Team:** My teammates explored boosting (`XGBoost`, `CatBoost`, `HistGradientBoosting`) and neural/kernel methods (`MLP`, `SVM`, `TabPFN`, `TabICL`), leaving parallel tree bagging unexplored.
* **Variance Reduction & Interpretability:** Unlike boosting (which builds trees sequentially to fit residuals), Random Forest and ExtraTrees train 500 independent trees in parallel on bootstrapped subsets, reducing variance and providing clean Gini feature importance rankings for our presentation.

### 2. Methodology & Leakage Control
* **In-Fold Median Imputation:** Because scikit-learn's `RandomForest` and `ExtraTrees` do not accept `NaN` values in continuous columns (`CabinNum`), a `SimpleImputer(strategy="median")` was fit strictly inside each training fold before transforming validation and test splits.
* **Randomized Split Thresholds (`ExtraTrees`):** Combined standard `RandomForestClassifier` (`max_depth=14`) with `ExtraTreesClassifier` (`max_depth=16`), which selects split cut-points randomly rather than greedily to further regularize continuous features.

### 3. Key Observations & What I Learned
* **Boosting vs. Bagging Trade-off:** Gradient Boosting (`sub2`: `0.81019` CV) outperformed Bagging (`sub3`: `0.80536` CV) by `0.00483`, confirming that sequential error correction captures finer interactions on this dataset than parallel variance reduction alone. However, `ExtraTrees` (`0.80709`) notably outperformed `RandomForest` (`0.80306`) because random split thresholds reduce overfitting on continuous IDs like `CabinNum` and `Group`.
* **Feature Importance Validation:** Gini importance rankings confirmed that my engineered domain features accounted for 4 of the top 5 predictors (`TotalSpend`: `0.0644`, `LogTotalSpend`: `0.0626`, `Share_FoodCourt`: `0.0508`, `NumAmenitiesUsed`: `0.0505`, `HasSpent`: `0.0441`), along with `GroupMeanSpend` (`0.0292`).
* **Next Step (`sub4`):** Even though Bagging scores slightly lower than Boosting alone, its errors are structurally uncorrelated with sequential boosting errors. For `sub4`, I will build a **cross-paradigm ensemble** combining my Domain-HGB (`sub2`), ExtraTrees/RF Bagging (`sub3`), and an `MLPClassifier` neural network, plus out-of-fold decision threshold optimization.

---

## Submission 4 (`sub4`): Cross-Paradigm Ensemble & Out-of-Fold Threshold Optimization

* **Submission File:** `naela-cross-ensemble-sub4.csv`
* **Script:** `src/sub4_cross_ensemble.py`
* **Model Families Combined:**
  1. **Gradient Boosting (`HistGradientBoostingClassifier`):** `55%` weight (`0.81019` solo CV)
  2. **Tree Bagging (`RandomForest` + `ExtraTrees`):** `25%` weight (`0.80536` solo CV)
  3. **Neural Network (`MLPClassifier` with `SimpleImputer` + `StandardScaler`):** `20%` weight (`0.79880` solo CV)
* **Scores:**
  * **Ensemble 5-Fold CV (default `0.500` cutoff):** `0.80973`
  * **Ensemble 5-Fold CV (tuned `0.525` cutoff):** `0.81100` (`+0.00288` vs. `sub1`)
  * **Kaggle Public Leaderboard:** `0.80500`

### 1. Why I Chose This Approach
* **True Algorithmic Diversity:** Rather than blending slight variations of the same GBDT algorithm, I combined three structurally distinct paradigms—sequential boosting (`HGB`), parallel randomized bagging (`RF + ET`), and continuous neural network hyperplanes (`MLP`)—trained on the exact same 5-fold split and domain-engineered features.
* **Post-Processing Decision Boundary Check:** Because blended probability distributions from differently calibrated models can shift slightly around `0.50`, testing decision thresholds (`0.470` to `0.530`) on out-of-fold validation predictions verifies whether a tighter cutoff improves classification accuracy.

### 2. Key Observations & What I Learned
* **Tabular Paradigm Hierarchy:** On structured tabular data (~8.7k rows), Gradient Boosting (`0.81019`) outperformed Tree Bagging (`0.80536`), which in turn outperformed a standard Neural Network (`0.79880`) even after median imputation and `StandardScaler` normalization.
* **Threshold Sensitivity & Overfitting Awareness:** Shifting the probability threshold from `0.500` to `0.525` boosted 5-fold CV from `0.80973` to `0.81100`. Comparing the Public Leaderboard score against `sub2` (`0.80360`) also serves as a practical check on whether post-hoc threshold tuning generalizes or slightly overfits validation folds.

---

## Summary Progression Table (For Presentation Slides)

| Run | Script | Approach & Key Addition | 5-Fold CV | Kaggle Public LB |
| :--- | :--- | :--- | :---: | :---: |
| **`sub1`** | `sub1_baseline.py` | Baseline `HistGradientBoosting` + parsed `Cabin`, `GroupSize`, `TotalSpend` | `0.80812` | `0.80149` |
| **`sub2`** | `sub2_domain_fe.py` | + Deterministic domain imputation (`CryoSleep`/Group/Deck) & log-spend features | `0.81019` | `0.80360` |
| **`sub3`** | `sub3_bagging_models.py` | Tree Bagging paradigm (`RandomForest` + `ExtraTrees`) + feature importance | `0.80536` | `0.80149` |
| **`sub4`** | `sub4_cross_ensemble.py` | Cross-paradigm blend (`55% HGB + 25% Bagging + 20% MLP`) + threshold (`0.525`) | `0.81100` | `0.80500` |

---

## Submission 5 (`sub5`): Domain Feature Engineering V2 & Post-Hoc Threshold Tuning (CV-LB Divergence Diagnostic)

* **Submission File:** `naela-domain-v2-postproc-sub5.csv`
* **Script:** `src/sub5_domain_v2_postproc.py`
* **Model Families Combined:**
  1. **Gradient Boosting (`HistGradientBoostingClassifier`):** `50%` weight (`0.81410` solo CV)
  2. **Tree Bagging (`35% RandomForest` + `65% ExtraTrees`):** `30%` weight (`0.80801` solo CV)
  3. **Neural Network (`MLPClassifier` with `SimpleImputer` + `StandardScaler`):** `20%` weight (`0.80122` solo CV)
* **Scores:**
  * **Probability Blend 5-Fold CV (`t=0.500`):** `0.81422`
  * **Rank-Averaged Blend 5-Fold CV (`t=0.500`):** `0.81318`
  * **Tuned Probability Blend 5-Fold CV (`t=0.530`):** `0.81514` (`+0.00702` vs. `sub1`)
  * **Kaggle Public Leaderboard:** `0.80079` (`-0.00421` vs. `sub4`)

### 1. Why I Chose This Experiment
* **Expanding Domain Features Across All Three Paradigms:** Instead of adopting algorithms already explored by teammates, I tested whether ship-layout chunking (`CabinRegion`), directional spending splits (`NegSpend` vs. `PosSpend`), and group-relative behavioral contrasts (`SpendDiffFromGroup`, `AgeDiffFromGroup`) would lift all three of my existing model families (`HGB`, `Bagging`, `MLP`).
* **Post-Processing Validation Check:** Tested cabin-mate probability smoothing before submission; local CV dropped from `0.81008` to `0.80617` due to mixing noisy test predictions with ground-truth neighbors, so that step was discarded prior to exporting `sub5`.

### 2. Key Observations & What I Learned (CV-LB Divergence)
* **Local CV vs. Public Leaderboard Divergence (`0.81514` vs. `0.80079`):** Although Domain FE V2 lifted every individual model on random 5-fold CV (`HGB`: `0.81410`, `Bagging`: `0.80801`, `MLP`: `0.80122`), the public leaderboard score dropped by `0.00421` compared to `sub4` (`0.80500`). Two root causes explain this gap:
  1. **Post-Hoc Threshold Overfitting:** Grid-searching the probability threshold up to `0.530` on out-of-fold predictions overfit the training distribution and misclassified borderline positive passengers in the balanced (`50.36% / 49.64%`) test set.
  2. **Group Leakage in Random `StratifiedKFold`:** Adding group-contrast features (`SpendDiffFromGroup`, `AgeDiffFromGroup`) alongside raw `Group` IDs enabled trees to exploit shared family membership across random train/validation splits that do not exist for unseen test groups.
* **Next Step (`sub6`):** Replace random `StratifiedKFold` with leak-free `StratifiedGroupKFold(groups=Group)` so travel groups stay intact, drop raw `Group` IDs and noisy `VIP` flags, keep the classification threshold fixed at `0.500`, and train a regularized Level-2 `LogisticRegression` meta-stacker.

---

## Submission 6 (`sub6`): Leak-Free `StratifiedGroupKFold` & Level-2 Meta-Stacker

* **Submission File:** `naela-groupcv-stack-sub6.csv`
* **Script:** `src/sub6_groupcv_stacking.py`
* **Model Families Combined:** Level-2 `LogisticRegression(C=0.5)` meta-stacker over out-of-fold probabilities from `HistGradientBoosting` (`0.81548`), `ExtraTrees` (`0.81031`), `RandomForest` (`0.80421`), and `MLPClassifier` (`0.80456`)
* **Scores:**
  * **Leak-Free 5-Fold `StratifiedGroupKFold` CV (`t=0.500`):** `0.81318` (Solo `HGB`: `0.81548`)
  * **Kaggle Public Leaderboard:** `0.80336` (`+0.00257` recovery vs. `sub5`, `-0.00164` vs. `sub4`)

### 1. Why I Chose This Experiment
* **Eliminating Family Split Leakage:** Replaced random `StratifiedKFold` with `StratifiedGroupKFold(groups=Group)` so entire travel parties remain strictly in either training or validation folds, aligning local CV with unseen test groups.
* **Removing Overfitting Levers:** Dropped raw `Group` integer IDs, removed noisy `VIP` indicators, and fixed the decision threshold at `0.500` to eliminate post-hoc cutoff overfitting seen in `sub5`.

### 2. Key Observations & Why `sub5`/`sub6` Trailed `sub4` (`0.80500`)
* **Recovery vs. `sub5` (`0.80079` $\rightarrow$ `0.80336`):** Fixing the threshold at `0.500` and removing raw `Group` ID memorization recovered `+0.00257` on the public leaderboard.
* **Why `sub4` (`0.80500`) Still Outperformed `sub6` (`0.80336`):**
  1. **Feature Collinearity & Sparse Bins:** One-hot encoding `CabinRegion` (`CabinNum // 300`) and adding 19 overlapping spend transformations diluted random feature subsampling in `RandomForest`/`ExtraTrees` and introduced sparse hull bins.
  2. **Loss of Safe Group Aggregates:** Dropping `GroupMeanSpend` and `GroupCryoRate` removed useful group context, while stacking weaker base models (`RF`: `0.80421`, `MLP`: `0.80456`) pulled down the strong solo `HistGradientBoosting` model (`0.81548`).

  ---

## Submission 7 (`sub7`): Pruned Domain Features & 10-Fold `StratifiedGroupKFold` Multi-Colsample Blend

* **Submission File:** `naela-pruned-10fold-sub7.csv`
* **Script:** `src/sub7_pruned_10fold_gbdt.py`
* **Model Families Combined:**
  1. **`HistGradientBoosting` (`max_features=0.75`, `L2=2.5`, `max_leaf_nodes=23`):** `45%` weight (`0.81387` 10-fold GroupCV)
  2. **`HistGradientBoosting` (`max_features=0.85`, `L2=1.0`, `max_leaf_nodes=31`):** `35%` weight (`0.81456` 10-fold GroupCV)
  3. **`ExtraTreesClassifier` (`n_estimators=600`, `max_depth=16`):** `20%` weight (`0.80778` 10-fold GroupCV)
* **Scores:**
  * **10-Fold Leak-Free `StratifiedGroupKFold` CV (`t=0.500`):** `0.81514` (`+0.00196` vs. `sub6` stacker)
  * **Kaggle Public Leaderboard:** `0.80570` (`+0.00234` vs. `sub6`, `+0.00070` vs. `sub4`, `+0.00421` vs. `sub1` baseline)

### 1. Why I Chose This Architecture
* **Feature Pruning:** Removed sparse `CabinRegion` bins, collinear spend contrast ratios, noisy `VIP` indicators, and memorizable raw `Group` integer IDs while preserving high-signal log-transformed directional spending (`Log_NegSpend`, `Log_PosSpend`) and group-level aggregates (`GroupMeanSpend`, `GroupCryoRate`).
* **Feature-Subsampled Boosting (`max_features < 1.0`):** Introduced column subsampling (`0.75` and `0.85`) into `HistGradientBoostingClassifier` alongside `ExtraTreesClassifier` across 10 leak-free group folds (`90%` of travel groups per training split) with the classification threshold locked at `0.500`.

### 2. Key Observations & What I Learned
* **Leak-Free Validation Alignment:** Unlike `sub5` (where `0.81514` CV was inflated by random-split family leakage and threshold tuning), achieving `0.81514` on 10-fold `StratifiedGroupKFold` at `t=0.500` translated directly into a new personal best on the Kaggle Public Leaderboard (`0.80570`).
* **Pruned Signal Over Complex Stacking:** Dropping weak/noisy base models (`MLP`, `RandomForest`) and sparse bins in favor of regularized, column-subsampled GBDTs + `ExtraTrees` produced cleaner generalization than the Level-2 logistic meta-stacker (`sub6`: `0.80336`).


---

## Submission 8 (`sub8`): Pre-Imputation Missingness Indicators & Multi-Seed 10-Fold `StratifiedGroupKFold` Blend

* **Submission File:** `naela-multiseed-missingness-sub8.csv`
* **Script:** `src/sub8_monotonic_multiseed.py`
* **Model Families Combined (3 Seeds $\times$ 10 Group Folds = 90 Models):**
  1. **`HistGradientBoosting` (`max_leaf_nodes=31`, `max_features=0.85`, `L2=1.0`):** `45%` weight (`0.81571` 10-fold GroupCV)
  2. **`HistGradientBoosting` (`max_leaf_nodes=23`, `max_features=0.75`, `L2=2.5`):** `35%` weight (`0.81491` 10-fold GroupCV)
  3. **`ExtraTreesClassifier` (`n_estimators=500`, `max_depth=16`):** `20%` weight (`0.80801` 10-fold GroupCV)
* **Scores:**
  * **10-Fold Leak-Free `StratifiedGroupKFold` CV (`t=0.500`):** `0.81560` (`+0.00046` vs. `sub7`)
  * **Kaggle Public Leaderboard:** `0.80897` (`+0.00327` vs. `sub7`, `+0.00748` vs. `sub1` baseline)

### 1. Why I Chose This Architecture
* **Rejected Monotonic Constraints via Local CV Gatekeeping:** An initial test enforcing global `monotonic_cst` on spending columns dropped 10-fold GroupCV from `0.81514` (`sub7`) to `0.81364` because spending effects interact non-linearly with `HomePlanet` and `Deck`; that candidate was discarded before submission.
* **Pre-Imputation Missingness Signals (`Missing_*`, `NumMissingSpend`):** Recorded binary missingness flags *before* deterministic domain imputation so trees could distinguish genuinely observed zero-spenders from reconstructed records.
* **Multi-Seed Variance Reduction (`3 Seeds` $\times$ `10 Group Folds`):** Averaged predictions across 3 independent random seeds on 10 leak-free `StratifiedGroupKFold` splits with the decision threshold fixed at `0.500`.

### 2. Key Observations & What I Learned
* **Biggest Single-Step Public Leaderboard Jump (`+0.00327`):** Combining pre-imputation missingness indicators with multi-seed averaging lifted every individual model (`0.81571`, `0.81491`, `0.80801`) and produced a `0.80897` Public LB score—outperforming all classical and deep-learning models trained from scratch across the team.

---

## Master Progression Summary (`sub1` – `sub8`)

| Sub | Script | Key Hypothesis & Method | Local CV | Public LB | Key Takeaway |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`sub1`** | `sub1_baseline_hgb.py` | 5-fold Stratified baseline `HistGradientBoosting` + structural ID parsing | `0.80812` | `0.80149` | Clean reproducible benchmark without categorical binning bugs |
| **`sub2`** | `sub2_domain_fe.py` | Deterministic `CryoSleep`/group/deck imputation + log/share spend features | `0.81019` | `0.80360` | Domain-informed recovery outperformed generic median imputation (`+0.00211` LB) |
| **`sub3`** | `sub3_bagging_rf_et.py` | Tree bagging (`RandomForest` + `ExtraTrees`) + permutation feature importance | `0.80536` | `0.80149` | High-variance bagging trails boosting solo, providing structural diversity |
| **`sub4`** | `sub4_cross_ensemble.py` | Cross-paradigm blend (`HGB` + `Bagging` + `MLP`) + OOF threshold tuning | `0.81100` | `0.80500` | Combining 3 distinct model families beat every individual model (`+0.00140` LB) |
| **`sub5`** | `sub5_domain_v2_postproc.py` | Domain FE V2 (`CabinRegion`, contrasts) + threshold search (`t=0.530`) | `0.81514` | `0.80079` | Diagnosed CV-LB divergence from random-split family leakage & cutoff tuning |
| **`sub6`** | `sub6_groupcv_stacking.py` | Leak-free `StratifiedGroupKFold` + Level-2 `LogisticRegression` meta-stacker | `0.81318` | `0.80336` | Eliminating group leakage & cutoff tuning recovered `+0.00257` LB |
| **`sub7`** | `sub7_pruned_10fold_gbdt.py` | Pruned domain features + 10-fold GroupKFold colsample `HGB` & `ExtraTrees` | `0.81514` | `0.80570` | Pruned features + column subsampling aligned GroupCV with a new LB best |
| **`sub8`** | `sub8_monotonic_multiseed.py` | Pre-imputation missingness indicators + 3-seed $\times$ 10-fold GroupKFold blend | **`0.81560`** | **`0.80897`** | Missingness flags + multi-seed variance reduction achieved **`+0.00748` total LB gain** |