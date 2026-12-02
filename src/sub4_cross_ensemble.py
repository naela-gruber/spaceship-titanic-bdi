import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# 1. Load raw data and apply deterministic domain FE
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train["Transported"].astype(int)

full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

full["Group"] = full["PassengerId"].str.split("_").str[0].astype(int)
full["GroupSize"] = full.groupby("Group")["Group"].transform("count")
full["LastName"] = full["Name"].str.split().str[-1]

cabin_parts = full["Cabin"].str.split("/", expand=True)
full["Deck"] = cabin_parts[0]
full["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
full["Side"] = cabin_parts[2]

# Deterministic domain imputation
no_spend_mask = (full["CryoSleep"] == True) | (full["Age"] <= 12)
for col in spend_cols:
    full.loc[no_spend_mask & full[col].isna(), col] = 0.0

known_spend = full[spend_cols].sum(axis=1, min_count=1)
full.loc[(known_spend > 0) & full["CryoSleep"].isna(), "CryoSleep"] = False

group_planet = full.groupby("Group")["HomePlanet"].transform(
    lambda s: s.mode()[0] if not s.mode().empty else np.nan
)
full["HomePlanet"] = full["HomePlanet"].fillna(group_planet)

name_planet = full.groupby("LastName")["HomePlanet"].transform(
    lambda s: s.mode()[0] if not s.mode().empty else np.nan
)
full["HomePlanet"] = full["HomePlanet"].fillna(name_planet)

full.loc[full["HomePlanet"].isna() & full["Deck"].isin(["A", "B", "C", "T"]), "HomePlanet"] = "Europa"
full.loc[full["HomePlanet"].isna() & (full["Deck"] == "G"), "HomePlanet"] = "Earth"

group_side = full.groupby("Group")["Side"].transform(
    lambda s: s.mode()[0] if not s.mode().empty else np.nan
)
full["Side"] = full["Side"].fillna(group_side)

group_deck = full.groupby("Group")["Deck"].transform(
    lambda s: s.mode()[0] if not s.mode().empty else np.nan
)
full["Deck"] = full["Deck"].fillna(group_deck)

for col in spend_cols:
    full[col] = full[col].fillna(0.0)
full["Age"] = full["Age"].fillna(full["Age"].median())

# Domain features
full["TotalSpend"] = full[spend_cols].sum(axis=1)
full["LogTotalSpend"] = np.log1p(full["TotalSpend"])
full["HasSpent"] = (full["TotalSpend"] > 0).astype(int)
full["NumAmenitiesUsed"] = (full[spend_cols] > 0).sum(axis=1)
full["IsSolo"] = (full["GroupSize"] == 1).astype(int)
full["IsChild"] = (full["Age"] <= 12).astype(int)

for col in spend_cols:
    full[f"Log_{col}"] = np.log1p(full[col])
    full[f"Share_{col}"] = np.where(full["TotalSpend"] > 0, full[col] / full["TotalSpend"], 0.0)

full["GroupMeanSpend"] = full.groupby("Group")["TotalSpend"].transform("mean")
full["CryoSleepNum"] = full["CryoSleep"].map({True: 1.0, False: 0.0})
full["GroupCryoRate"] = full.groupby("Group")["CryoSleepNum"].transform("mean")

full = full.drop(columns=["PassengerId", "Cabin", "Name", "LastName", "CryoSleepNum"])
cat_cols = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]
full = pd.get_dummies(full, columns=cat_cols, dtype=float)

X = full.iloc[:len(train)].copy()
X_test = full.iloc[len(train):].copy()

# 2. Train Family 1 (HistGradientBoosting) and Family 3 (Neural Network MLP)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_hgb = np.zeros(len(X))
test_hgb = np.zeros(len(X_test))

oof_mlp = np.zeros(len(X))
test_mlp = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    # Family 1: HistGradientBoosting
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_leaf_nodes=31,
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=50,
        random_state=42
    )
    hgb.fit(X_tr, y_tr)
    oof_hgb[val_idx] = hgb.predict_proba(X_va)[:, 1]
    test_hgb += hgb.predict_proba(X_test)[:, 1] / skf.n_splits
    
    # Family 3: Neural Network (MLP with Median Imputation + Standard Scaling)
    mlp = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            max_iter=300,
            random_state=42 + fold
        )
    )
    mlp.fit(X_tr, y_tr)
    oof_mlp[val_idx] = mlp.predict_proba(X_va)[:, 1]
    test_mlp += mlp.predict_proba(X_test)[:, 1] / skf.n_splits

# Load Family 2 (Random Forest + ExtraTrees Bagging saved from sub3)
oof_bagging = np.load("src/oof_bagging.npy")
test_bagging = np.load("src/test_bagging.npy")

print("--- Individual Model Family 5-Fold CV Scores ---")
print(f"1. Gradient Boosting (HGB):     {accuracy_score(y, oof_hgb > 0.5):.5f}")
print(f"2. Tree Bagging (RF + ET):      {accuracy_score(y, oof_bagging > 0.5):.5f}")
print(f"3. Neural Network (MLP):        {accuracy_score(y, oof_mlp > 0.5):.5f}")

# 3. Cross-Paradigm Probability Blending (Boosting + Bagging + Neural Net)
# Weighting emphasizes strongest tabular learner (HGB) while adding uncorrelated Bagging & MLP signal
w_hgb, w_bag, w_mlp = 0.55, 0.25, 0.20
oof_ens = w_hgb * oof_hgb + w_bag * oof_bagging + w_mlp * oof_mlp
test_ens = w_hgb * test_hgb + w_bag * test_bagging + w_mlp * test_mlp

default_ens_acc = accuracy_score(y, oof_ens > 0.50)
print(f"\n---> Cross-Paradigm Ensemble CV (threshold=0.50): {default_ens_acc:.5f}")

# 4. Out-of-Fold Decision Threshold Optimization
thresholds = np.arange(0.47, 0.535, 0.005)
best_thresh = 0.50
best_acc = default_ens_acc

for t in thresholds:
    acc = accuracy_score(y, oof_ens > t)
    if acc > best_acc:
        best_acc = acc
        best_thresh = t

print(f"---> Best OOF Threshold: {best_thresh:.3f} | Tuned CV Accuracy: {best_acc:.5f}")

# 5. Export Final Kaggle Submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_ens > best_thresh)
})
sub_path = "submissions/naela-cross-ensemble-sub4.csv"
submission.to_csv(sub_path, index=False)
print(f"\nSaved {sub_path} ({len(submission)} rows)")