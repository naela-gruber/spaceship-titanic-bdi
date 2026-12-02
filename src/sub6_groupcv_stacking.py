import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score

# 1. Load raw data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train["Transported"].astype(int)

full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Parse structural IDs (keep Group ONLY for deterministic imputation & GroupKFold splitting)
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

# Generalizing Domain Features (no raw Group IDs, no VIP noise)
full["CabinRegion"] = (full["CabinNum"] // 300).fillna(-1).astype(int)
full["NegSpend"] = full["Spa"] + full["VRDeck"] + full["RoomService"]
full["PosSpend"] = full["FoodCourt"] + full["ShoppingMall"]
full["TotalSpend"] = full[spend_cols].sum(axis=1)
full["LogTotalSpend"] = np.log1p(full["TotalSpend"])
full["LogNegSpend"] = np.log1p(full["NegSpend"])
full["LogPosSpend"] = np.log1p(full["PosSpend"])
full["SpendBalance"] = (full["PosSpend"] - full["NegSpend"]) / (full["TotalSpend"] + 1.0)

full["HasSpent"] = (full["TotalSpend"] > 0).astype(int)
full["NumAmenitiesUsed"] = (full[spend_cols] > 0).sum(axis=1)
full["IsSolo"] = (full["GroupSize"] == 1).astype(int)
full["IsChild"] = (full["Age"] <= 12).astype(int)

for col in spend_cols:
    full[f"Log_{col}"] = np.log1p(full[col])
    full[f"Share_{col}"] = np.where(full["TotalSpend"] > 0, full[col] / full["TotalSpend"], 0.0)

# Drop raw Group ID, PassengerId, Cabin, Name, LastName, and noisy VIP column
full = full.drop(columns=["_Group", "PassengerId", "Cabin", "Name", "LastName", "VIP"])
cat_cols = ["HomePlanet", "CryoSleep", "Destination", "Deck", "Side", "CabinRegion"]
full = pd.get_dummies(full, columns=cat_cols, dtype=float)

X = full.iloc[:len(train)].copy()
X_test = full.iloc[len(train):].copy()
train_groups = groups_all.iloc[:len(train)].values

# 2. Leak-Free StratifiedGroupKFold (keeps travel groups intact!)
sgkf = StratifiedGroupKFold(n_splits=5)
oof_hgb, test_hgb = np.zeros(len(X)), np.zeros(len(X_test))
oof_et, test_et = np.zeros(len(X)), np.zeros(len(X_test))
oof_rf, test_rf = np.zeros(len(X)), np.zeros(len(X_test))
oof_mlp, test_mlp = np.zeros(len(X)), np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups=train_groups), 1):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    # Model 1: Regularized HistGradientBoosting
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.04, max_leaf_nodes=25, min_samples_leaf=25,
        l2_regularization=2.0, max_iter=1000, early_stopping=True,
        n_iter_no_change=50, random_state=42 + fold
    )
    hgb.fit(X_tr, y_tr)
    oof_hgb[val_idx] = hgb.predict_proba(X_va)[:, 1]
    test_hgb += hgb.predict_proba(X_test)[:, 1] / sgkf.n_splits
    
    # Imputed matrix for Bagging & Neural Net
    imp = SimpleImputer(strategy="median")
    X_tr_imp = imp.fit_transform(X_tr)
    X_va_imp = imp.transform(X_va)
    X_te_imp = imp.transform(X_test)
    
    # Model 2: ExtraTrees
    et = ExtraTreesClassifier(n_estimators=600, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=142 + fold)
    et.fit(X_tr_imp, y_tr)
    oof_et[val_idx] = et.predict_proba(X_va_imp)[:, 1]
    test_et += et.predict_proba(X_te_imp)[:, 1] / sgkf.n_splits
    
    # Model 3: RandomForest
    rf = RandomForestClassifier(n_estimators=600, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=42 + fold)
    rf.fit(X_tr_imp, y_tr)
    oof_rf[val_idx] = rf.predict_proba(X_va_imp)[:, 1]
    test_rf += rf.predict_proba(X_te_imp)[:, 1] / sgkf.n_splits
    
    # Model 4: Neural Network (MLP)
    mlp = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=2.0, early_stopping=True, random_state=42 + fold)
    )
    mlp.fit(X_tr, y_tr)
    oof_mlp[val_idx] = mlp.predict_proba(X_va)[:, 1]
    test_mlp += mlp.predict_proba(X_test)[:, 1] / sgkf.n_splits

print("--- Leak-Free GroupKFold Individual CV Scores ---")
print(f"1. HistGradientBoosting: {accuracy_score(y, oof_hgb > 0.5):.5f}")
print(f"2. ExtraTrees:           {accuracy_score(y, oof_et > 0.5):.5f}")
print(f"3. RandomForest:         {accuracy_score(y, oof_rf > 0.5):.5f}")
print(f"4. Neural Net (MLP):     {accuracy_score(y, oof_mlp > 0.5):.5f}")

# 3. Level-2 Out-of-Fold Logistic Regression Meta-Stacker (threshold fixed at 0.50)
meta_X = np.column_stack([oof_hgb, oof_et, oof_rf, oof_mlp])
meta_test = np.column_stack([test_hgb, test_et, test_rf, test_mlp])

oof_stack = np.zeros(len(X))
test_stack = np.zeros(len(X_test))

for train_idx, val_idx in sgkf.split(X, y, groups=train_groups):
    meta_clf = LogisticRegression(C=0.5)
    meta_clf.fit(meta_X[train_idx], y.iloc[train_idx])
    oof_stack[val_idx] = meta_clf.predict_proba(meta_X[val_idx])[:, 1]
    test_stack += meta_clf.predict_proba(meta_test)[:, 1] / sgkf.n_splits

stack_acc = accuracy_score(y, oof_stack > 0.50)
print(f"\n---> Level-2 Meta-Stacker GroupKFold CV (t=0.500): {stack_acc:.5f}")

# Export submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_stack > 0.50)
})
sub_path = "submissions/naela-groupcv-stack-sub6.csv"
submission.to_csv(sub_path, index=False)
print(f"Saved {sub_path} ({len(submission)} rows)")