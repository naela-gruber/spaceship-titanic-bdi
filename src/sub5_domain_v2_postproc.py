import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

# 1. Load raw data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train["Transported"].astype(int)

full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Parse structural IDs
full["Group"] = full["PassengerId"].str.split("_").str[0].astype(int)
full["GroupSize"] = full.groupby("Group")["Group"].transform("count")
full["LastName"] = full["Name"].str.split().str[-1]

cabin_parts = full["Cabin"].str.split("/", expand=True)
full["Deck"] = cabin_parts[0]
full["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
full["Side"] = cabin_parts[2]

# Deterministic domain imputation (from sub2)
no_spend_mask = (full["CryoSleep"] == True) | (full["Age"] <= 12)
for col in spend_cols:
    full.loc[no_spend_mask & full[col].isna(), col] = 0.0

known_spend = full[spend_cols].sum(axis=1, min_count=1)
full.loc[(known_spend > 0) & full["CryoSleep"].isna(), "CryoSleep"] = False

for col_to_fill, group_key in [("HomePlanet", "Group"), ("HomePlanet", "LastName"), ("Side", "Group"), ("Deck", "Group")]:
    inferred = full.groupby(group_key)[col_to_fill].transform(
        lambda s: s.mode()[0] if not s.mode().empty else np.nan
    )
    full[col_to_fill] = full[col_to_fill].fillna(inferred)

full.loc[full["HomePlanet"].isna() & full["Deck"].isin(["A", "B", "C", "T"]), "HomePlanet"] = "Europa"
full.loc[full["HomePlanet"].isna() & (full["Deck"] == "G"), "HomePlanet"] = "Earth"

for col in spend_cols:
    full[col] = full[col].fillna(0.0)
full["Age"] = full["Age"].fillna(full["Age"].median())

# --- NEW DOMAIN FEATURES V2 ---
# 1. Hull Region Chunks (300-cabin blocks)
full["CabinRegion"] = (full["CabinNum"] // 300).fillna(-1).astype(int)

# 2. Behavioral Spend Split (Negative-transport vs Positive-transport amenities)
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

# 3. Group-Level Behavioral Contrasts
full["GroupMeanSpend"] = full.groupby("Group")["TotalSpend"].transform("mean")
full["SpendDiffFromGroup"] = full["TotalSpend"] - full["GroupMeanSpend"]
full["GroupMeanAge"] = full.groupby("Group")["Age"].transform("mean")
full["AgeDiffFromGroup"] = full["Age"] - full["GroupMeanAge"]
full["CryoSleepNum"] = full["CryoSleep"].map({True: 1.0, False: 0.0})
full["GroupCryoRate"] = full.groupby("Group")["CryoSleepNum"].transform("mean")

# Save exact Cabin+Cryo key for domain post-processing before dropping strings
cabin_cryo_key = (
    full["Deck"].fillna("U") + "_" +
    full["CabinNum"].fillna(-1).astype(str) + "_" +
    full["Side"].fillna("U") + "_" +
    full["CryoSleep"].astype(str)
)

full = full.drop(columns=["PassengerId", "Cabin", "Name", "LastName", "CryoSleepNum"])
cat_cols = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side", "CabinRegion"]
full = pd.get_dummies(full, columns=cat_cols, dtype=float)

X = full.iloc[:len(train)].copy()
X_test = full.iloc[len(train):].copy()

# 2. 5-Fold CV across your 3 Core Paradigms (HGB + Bagging V2 + MLP V2)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_hgb, test_hgb = np.zeros(len(X)), np.zeros(len(X_test))
oof_bag, test_bag = np.zeros(len(X)), np.zeros(len(X_test))
oof_mlp, test_mlp = np.zeros(len(X)), np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    # Gradient Boosting (keep optimal leaf structure from sub2)
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=31,
        max_iter=1000, early_stopping=True,
        n_iter_no_change=50, random_state=42
    )
    hgb.fit(X_tr, y_tr)
    oof_hgb[val_idx] = hgb.predict_proba(X_va)[:, 1]
    test_hgb += hgb.predict_proba(X_test)[:, 1] / skf.n_splits
    
    # Tree Bagging V2 (RF + ET)
    imp = SimpleImputer(strategy="median")
    X_tr_imp = imp.fit_transform(X_tr)
    X_va_imp = imp.transform(X_va)
    X_te_imp = imp.transform(X_test)
    
    rf = RandomForestClassifier(n_estimators=500, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=42 + fold)
    et = ExtraTreesClassifier(n_estimators=500, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=142 + fold)
    rf.fit(X_tr_imp, y_tr)
    et.fit(X_tr_imp, y_tr)
    
    oof_bag[val_idx] = 0.35 * rf.predict_proba(X_va_imp)[:, 1] + 0.65 * et.predict_proba(X_va_imp)[:, 1]
    test_bag += (0.35 * rf.predict_proba(X_te_imp)[:, 1] + 0.65 * et.predict_proba(X_te_imp)[:, 1]) / skf.n_splits
    
    # Neural Network V2 (MLP)
    mlp = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, early_stopping=True, random_state=42 + fold)
    )
    mlp.fit(X_tr, y_tr)
    oof_mlp[val_idx] = mlp.predict_proba(X_va)[:, 1]
    test_mlp += mlp.predict_proba(X_test)[:, 1] / skf.n_splits

print("--- Feature Engineering V2 Individual CV Scores ---")
print(f"1. Gradient Boosting (HGB): {accuracy_score(y, oof_hgb > 0.5):.5f}")
print(f"2. Tree Bagging (RF+ET):    {accuracy_score(y, oof_bag > 0.5):.5f}")
print(f"3. Neural Network (MLP):    {accuracy_score(y, oof_mlp > 0.5):.5f}")

# 3. Rank-Averaged + Probability Blend across all 3 paradigms
from scipy.stats import rankdata

def to_rank(arr):
    return rankdata(arr) / len(arr)

oof_prob_blend = 0.50 * oof_hgb + 0.30 * oof_bag + 0.20 * oof_mlp
test_prob_blend = 0.50 * test_hgb + 0.30 * test_bag + 0.20 * test_mlp

oof_rank_blend = 0.50 * to_rank(oof_hgb) + 0.30 * to_rank(oof_bag) + 0.20 * to_rank(oof_mlp)
test_rank_blend = 0.50 * to_rank(test_hgb) + 0.30 * to_rank(test_bag) + 0.20 * to_rank(test_mlp)

print(f"\nProbability Blend CV (t=0.50): {accuracy_score(y, oof_prob_blend > 0.50):.5f}")
print(f"Rank-Averaged Blend CV (t=0.50): {accuracy_score(y, oof_rank_blend > 0.50):.5f}")

# Tune threshold on Probability Blend
best_t, best_acc = 0.50, accuracy_score(y, oof_prob_blend > 0.50)
for t in np.arange(0.48, 0.53, 0.005):
    acc = accuracy_score(y, oof_prob_blend > t)
    if acc > best_acc:
        best_acc, best_t = acc, t

print(f"Tuned Probability Blend CV (t={best_t:.3f}): {best_acc:.5f}")

# Export submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": (test_prob_blend > best_t)
})
sub_path = "submissions/naela-domain-v2-postproc-sub5.csv"
submission.to_csv(sub_path, index=False)
print(f"\nSaved {sub_path} ({len(submission)} rows)")