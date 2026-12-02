import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score

# 1. Load raw data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train["Transported"].astype(int)

full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Preserve binary missingness flags BEFORE deterministic recovery
for col in ["HomePlanet", "CryoSleep", "Cabin", "Destination", "Age"]:
    full[f"Missing_{col}"] = full[col].isna().astype(int)
full["NumMissingSpend"] = full[spend_cols].isna().sum(axis=1)

# Parse structural IDs (_Group kept strictly for imputation & GroupKFold splitting)
groups_all = full["PassengerId"].str.split("_").str[0].astype(int)
full["_Group"] = groups_all
full["GroupSize"] = full.groupby("_Group")["_Group"].transform("count")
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

for col_to_fill, group_key in [("HomePlanet", "_Group"), ("HomePlanet", "LastName"), ("Side", "_Group"), ("Deck", "_Group")]:
    inferred = full.groupby(group_key)[col_to_fill].transform(
        lambda s: s.mode()[0] if not s.mode().empty else np.nan
    )
    full[col_to_fill] = full[col_to_fill].fillna(inferred)

full.loc[full["HomePlanet"].isna() & full["Deck"].isin(["A", "B", "C", "T"]), "HomePlanet"] = "Europa"
full.loc[full["HomePlanet"].isna() & (full["Deck"] == "G"), "HomePlanet"] = "Earth"

for col in spend_cols:
    full[col] = full[col].fillna(0.0)
full["Age"] = full["Age"].fillna(full["Age"].median())

# High-signal domain features (proven in sub7)
full["TotalSpend"] = full[spend_cols].sum(axis=1)
full["LogTotalSpend"] = np.log1p(full["TotalSpend"])
full["Log_NegSpend"] = np.log1p(full["Spa"] + full["VRDeck"] + full["RoomService"])
full["Log_PosSpend"] = np.log1p(full["FoodCourt"] + full["ShoppingMall"])
full["HasSpent"] = (full["TotalSpend"] > 0).astype(int)
full["NumAmenitiesUsed"] = (full[spend_cols] > 0).sum(axis=1)
full["IsSolo"] = (full["GroupSize"] == 1).astype(int)
full["IsChild"] = (full["Age"] <= 12).astype(int)

for col in spend_cols:
    full[f"Log_{col}"] = np.log1p(full[col])
    full[f"Share_{col}"] = np.where(full["TotalSpend"] > 0, full[col] / full["TotalSpend"], 0.0)

full["GroupMeanSpend"] = full.groupby("_Group")["TotalSpend"].transform("mean")
full["CryoSleepNum"] = full["CryoSleep"].map({True: 1.0, False: 0.0})
full["GroupCryoRate"] = full.groupby("_Group")["CryoSleepNum"].transform("mean")

full = full.drop(columns=["_Group", "PassengerId", "Cabin", "Name", "LastName", "VIP", "CryoSleepNum"])
cat_cols = ["HomePlanet", "CryoSleep", "Destination", "Deck", "Side"]
full = pd.get_dummies(full, columns=cat_cols, dtype=float)

X = full.iloc[:len(train)].copy()
X_test = full.iloc[len(train):].copy()
train_groups = groups_all.iloc[:len(train)].values

# 2. Multi-Seed 10-Fold Leak-Free StratifiedGroupKFold
sgkf = StratifiedGroupKFold(n_splits=10)
seeds = [42, 2026, 777]

oof_hgb1, test_hgb1 = np.zeros(len(X)), np.zeros(len(X_test))
oof_hgb2, test_hgb2 = np.zeros(len(X)), np.zeros(len(X_test))
oof_et, test_et = np.zeros(len(X)), np.zeros(len(X_test))

for seed in seeds:
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups=train_groups), 1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

        # Model 1: Deeper Leaf-Wise HGB (sub7 HGB2 geometry across 3 seeds)
        hgb1 = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            max_features=0.85,
            max_iter=1200,
            early_stopping=True,
            n_iter_no_change=50,
            random_state=seed + fold
        )
        hgb1.fit(X_tr, y_tr)
        oof_hgb1[val_idx] += hgb1.predict_proba(X_va)[:, 1] / len(seeds)
        test_hgb1 += hgb1.predict_proba(X_test)[:, 1] / (len(seeds) * sgkf.n_splits)

        # Model 2: Compact Regularized HGB (sub7 HGB1 geometry across 3 seeds)
        hgb2 = HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_leaf_nodes=23,
            min_samples_leaf=25,
            l2_regularization=2.5,
            max_features=0.75,
            max_iter=1200,
            early_stopping=True,
            n_iter_no_change=50,
            random_state=seed + 100 + fold
        )
        hgb2.fit(X_tr, y_tr)
        oof_hgb2[val_idx] += hgb2.predict_proba(X_va)[:, 1] / len(seeds)
        test_hgb2 += hgb2.predict_proba(X_test)[:, 1] / (len(seeds) * sgkf.n_splits)

        # Model 3: ExtraTrees (randomized bagging across 3 seeds)
        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_tr)
        X_va_imp = imp.transform(X_va)
        X_te_imp = imp.transform(X_test)

        et = ExtraTreesClassifier(
            n_estimators=500,
            max_depth=16,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=seed + 200 + fold
        )
        et.fit(X_tr_imp, y_tr)
        oof_et[val_idx] += et.predict_proba(X_va_imp)[:, 1] / len(seeds)
        test_et += et.predict_proba(X_te_imp)[:, 1] / (len(seeds) * sgkf.n_splits)

print("--- Multi-Seed 10-Fold GroupKFold Individual Scores ---")
print(f"1. HGB (31 leaves, colsample=0.85): {accuracy_score(y, oof_hgb1 > 0.50):.5f}")
print(f"2. HGB (23 leaves, colsample=0.75): {accuracy_score(y, oof_hgb2 > 0.50):.5f}")
print(f"3. ExtraTrees (Bagging):            {accuracy_score(y, oof_et > 0.50):.5f}")

# 3. Blend (45% HGB1 + 35% HGB2 + 20% ExtraTrees, fixed t=0.500)
oof_blend = 0.45 * oof_hgb1 + 0.35 * oof_hgb2 + 0.20 * oof_et
test_blend = 0.45 * test_hgb1 + 0.35 * test_hgb2 + 0.20 * test_et
blend_acc = accuracy_score(y, oof_blend > 0.500)

print(f"\n---> Multi-Seed + Missingness Blend GroupCV (t=0.500): {blend_acc:.5f} (sub7 was 0.81514)")

# Export submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_blend > 0.500)
})
sub_path = "submissions/naela-multiseed-missingness-sub8.csv"
submission.to_csv(sub_path, index=False)
print(f"Saved {sub_path} ({len(submission)} rows)")