import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# 1. Load raw data and apply exact same deterministic domain FE from sub2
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

# 2. 5-Fold CV with Random Forest + ExtraTrees (Bagging Ensemble)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_rf = np.zeros(len(X))
oof_et = np.zeros(len(X))
test_rf = np.zeros(len(X_test))
test_et = np.zeros(len(X_test))
feature_importances = np.zeros(X.shape[1])

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    # Fit imputer strictly on training fold to prevent leakage
    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X.iloc[train_idx])
    X_va = imputer.transform(X.iloc[val_idx])
    X_te = imputer.transform(X_test)
    y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
    
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=14,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42 + fold
    )
    rf.fit(X_tr, y_tr)
    
    et = ExtraTreesClassifier(
        n_estimators=500,
        max_depth=16,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=142 + fold
    )
    et.fit(X_tr, y_tr)
    
    oof_rf[val_idx] = rf.predict_proba(X_va)[:, 1]
    oof_et[val_idx] = et.predict_proba(X_va)[:, 1]
    
    test_rf += rf.predict_proba(X_te)[:, 1] / skf.n_splits
    test_et += et.predict_proba(X_te)[:, 1] / skf.n_splits
    feature_importances += rf.feature_importances_ / skf.n_splits
    
    blend_fold = 0.5 * oof_rf[val_idx] + 0.5 * oof_et[val_idx]
    print(f"Fold {fold} | RF: {accuracy_score(y_va, oof_rf[val_idx] > 0.5):.5f} | "
          f"ET: {accuracy_score(y_va, oof_et[val_idx] > 0.5):.5f} | "
          f"Bagging Blend: {accuracy_score(y_va, blend_fold > 0.5):.5f}")

oof_bagging = 0.5 * oof_rf + 0.5 * oof_et
test_bagging = 0.5 * test_rf + 0.5 * test_et

print(f"\n---> Overall 5-Fold CV | Random Forest: {accuracy_score(y, oof_rf > 0.5):.5f}")
print(f"---> Overall 5-Fold CV | ExtraTrees:    {accuracy_score(y, oof_et > 0.5):.5f}")
print(f"---> Overall 5-Fold CV | Bagging Blend: {accuracy_score(y, oof_bagging > 0.5):.5f}")

# Print Top 12 Most Important Features for Presentation Slides
imp_df = pd.Series(feature_importances, index=X.columns).sort_values(ascending=False)
print("\n--- Top 12 Most Important Features (Random Forest) ---")
print(imp_df.head(12).round(4))

# Save OOF & test probabilities so we can blend them with HGB in sub4!
np.save("src/oof_bagging.npy", oof_bagging)
np.save("src/test_bagging.npy", test_bagging)

# Export Kaggle Submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_bagging > 0.5)
})
sub_path = "submissions/naela-bagging-rf-et-sub3.csv"
submission.to_csv(sub_path, index=False)
print(f"\nSaved {sub_path} ({len(submission)} rows)")