import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# 1. Load raw data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train["Transported"].astype(int)

full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Parse structural fields first
full["Group"] = full["PassengerId"].str.split("_").str[0].astype(int)
full["GroupSize"] = full.groupby("Group")["Group"].transform("count")
full["LastName"] = full["Name"].str.split().str[-1]

cabin_parts = full["Cabin"].str.split("/", expand=True)
full["Deck"] = cabin_parts[0]
full["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
full["Side"] = cabin_parts[2]

# --- DETERMINISTIC DOMAIN IMPUTATION ---

# Rule 1: CryoSleep == True or Age <= 12 -> all luxury spending is 0
no_spend_mask = (full["CryoSleep"] == True) | (full["Age"] <= 12)
for col in spend_cols:
    full.loc[no_spend_mask & full[col].isna(), col] = 0.0

# Rule 2: If known spending > 0, CryoSleep must be False
known_spend = full[spend_cols].sum(axis=1, min_count=1)
full.loc[(known_spend > 0) & full["CryoSleep"].isna(), "CryoSleep"] = False

# Rule 3: Recover HomePlanet from Group, then LastName, then Deck physics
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

# Rule 4: Recover Cabin Side (P/S) and Deck from Group members
group_side = full.groupby("Group")["Side"].transform(
    lambda s: s.mode()[0] if not s.mode().empty else np.nan
)
full["Side"] = full["Side"].fillna(group_side)

group_deck = full.groupby("Group")["Deck"].transform(
    lambda s: s.mode()[0] if not s.mode().empty else np.nan
)
full["Deck"] = full["Deck"].fillna(group_deck)

# Rule 5: Fill remaining missing spending with 0 (median for non-spenders) and Age with median
for col in spend_cols:
    full[col] = full[col].fillna(0.0)
full["Age"] = full["Age"].fillna(full["Age"].median())

# --- DOMAIN FEATURE ENGINEERING ---

full["TotalSpend"] = full[spend_cols].sum(axis=1)
full["LogTotalSpend"] = np.log1p(full["TotalSpend"])
full["HasSpent"] = (full["TotalSpend"] > 0).astype(int)
full["NumAmenitiesUsed"] = (full[spend_cols] > 0).sum(axis=1)
full["IsSolo"] = (full["GroupSize"] == 1).astype(int)
full["IsChild"] = (full["Age"] <= 12).astype(int)

# Log-transform individual spending columns and compute spending shares
for col in spend_cols:
    full[f"Log_{col}"] = np.log1p(full[col])
    full[f"Share_{col}"] = np.where(full["TotalSpend"] > 0, full[col] / full["TotalSpend"], 0.0)

# Group-level average spending and CryoSleep rate
full["GroupMeanSpend"] = full.groupby("Group")["TotalSpend"].transform("mean")
full["CryoSleepNum"] = full["CryoSleep"].map({True: 1.0, False: 0.0})
full["GroupCryoRate"] = full.groupby("Group")["CryoSleepNum"].transform("mean")

# Drop raw text columns and one-hot encode categoricals
full = full.drop(columns=["PassengerId", "Cabin", "Name", "LastName", "CryoSleepNum"])
cat_cols = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]
full = pd.get_dummies(full, columns=cat_cols, dtype=float)

X = full.iloc[:len(train)].copy()
X_test = full.iloc[len(train):].copy()

# 2. Exact Same 5-Fold Stratified CV as sub1
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(X))
test_probs = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_leaf_nodes=31,
        max_iter=1000,
        early_stopping=True,
        n_iter_no_change=50,
        random_state=42
    )
    model.fit(X_tr, y_tr)
    
    oof_probs[val_idx] = model.predict_proba(X_va)[:, 1]
    test_probs += model.predict_proba(X_test)[:, 1] / skf.n_splits
    
    fold_acc = accuracy_score(y_va, (oof_probs[val_idx] > 0.5).astype(int))
    print(f"Fold {fold} Accuracy: {fold_acc:.5f}")

cv_acc = accuracy_score(y, (oof_probs > 0.5).astype(int))
print(f"\n---> Overall 5-Fold CV Accuracy: {cv_acc:.5f} (sub1 was 0.80812)")

# 3. Export Kaggle Submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_probs > 0.5)
})
sub_path = "submissions/naela-domain-fe-sub2.csv"
submission.to_csv(sub_path, index=False)
print(f"Saved {sub_path} ({len(submission)} rows)")