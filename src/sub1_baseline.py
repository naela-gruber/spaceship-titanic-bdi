import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# 1. Load raw data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train["Transported"].astype(int)

# Combine train and test features so one-hot encoding creates identical columns
full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)

# Basic feature extraction
full["Group"] = full["PassengerId"].str.split("_").str[0].astype(int)
full["GroupSize"] = full.groupby("Group")["Group"].transform("count")

cabin_parts = full["Cabin"].str.split("/", expand=True)
full["Deck"] = cabin_parts[0]
full["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
full["Side"] = cabin_parts[2]

spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
full["TotalSpend"] = full[spend_cols].sum(axis=1)
full["HasSpent"] = (full["TotalSpend"] > 0).astype(int)

# Drop raw string columns and one-hot encode categoricals into pure numbers
full = full.drop(columns=["PassengerId", "Cabin", "Name"])
cat_cols = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]
full = pd.get_dummies(full, columns=cat_cols, dtype=float)

# Split back into train and test
X = full.iloc[:len(train)].copy()
X_test = full.iloc[len(train):].copy()

# 2. 5-Fold Stratified Cross-Validation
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
print(f"\n---> Overall 5-Fold CV Accuracy: {cv_acc:.5f}")

# 3. Export Kaggle Submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_probs > 0.5)
})
sub_path = "submissions/naela-hgb-baseline-sub1.csv"
submission.to_csv(sub_path, index=False)
print(f"Saved {sub_path} ({len(submission)} rows)")