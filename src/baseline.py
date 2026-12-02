import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# 1. Load data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

def engineer_features(df):
    df = df.copy()
    
    # Split PassengerId (gggg_pp) into Group
    df["Group"] = df["PassengerId"].str.split("_").str[0].astype(int)
    
    # Split Cabin (deck/num/side)
    cabin_parts = df["Cabin"].str.split("/", expand=True)
    df["Deck"] = cabin_parts[0]
    df["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
    df["Side"] = cabin_parts[2]
    
    # Total luxury spending
    spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    df["TotalSpend"] = df[spend_cols].sum(axis=1)
    df["HasSpent"] = (df["TotalSpend"] > 0).astype(int)
    
    # Convert categorical columns to category dtype
    cat_cols = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]
    for col in cat_cols:
        df[col] = df[col].astype("category")
        
    drop_cols = ["PassengerId", "Cabin", "Name"]
    if "Transported" in df.columns:
        drop_cols.append("Transported")
        
    return df.drop(columns=drop_cols)

# Compute GroupSize across all passengers on the ship
full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)
group_counts = full["PassengerId"].str.split("_").str[0].value_counts()

X = engineer_features(train)
X_test = engineer_features(test)

X["GroupSize"] = X["Group"].map(group_counts)
X_test["GroupSize"] = X_test["Group"].map(group_counts)
y = train["Transported"].astype(int)

# 2. 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_leaf_nodes=31,
        max_iter=1000,
        categorical_features="from_dtype",
        early_stopping=True,
        n_iter_no_change=50,
        random_state=42
    )
    model.fit(X_tr, y_tr)
    
    oof_preds[val_idx] = model.predict_proba(X_va)[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / skf.n_splits
    
    fold_acc = accuracy_score(y_va, (oof_preds[val_idx] > 0.5).astype(int))
    print(f"Fold {fold} Accuracy: {fold_acc:.5f}")

cv_acc = accuracy_score(y, (oof_preds > 0.5).astype(int))
print(f"\n---> Overall 5-Fold CV Accuracy: {cv_acc:.5f}")

# 3. Save submission in exact Kaggle format
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_preds > 0.5)
})
sub_path = "submissions/naela-hgb-sub1.csv"
submission.to_csv(sub_path, index=False)
print(f"Saved submission to {sub_path} ({len(submission)} rows)")