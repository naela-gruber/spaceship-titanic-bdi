import pandas as pd

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\n--- First 5 rows ---")
print(train.head())

print("\n--- Missing values in Train ---")
print(train.isna().sum())

print("\n--- Target distribution (Transported) ---")
print(train["Transported"].value_counts(normalize=True))