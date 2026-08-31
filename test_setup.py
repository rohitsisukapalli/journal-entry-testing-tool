import pandas as pd

pd.set_option("display.max_rows", None)

data = pd.read_csv("sample_journal_entries_small.csv")

# Test 1: Manual Entry Flag
data["flag_manual"] = data["source"] == "Manual"

# Test 2: Weekend Posting Flag
data["date"] = pd.to_datetime(data["date"])
data["flag_weekend"] = data["date"].dt.dayofweek >= 5

# Test 3: Round-Dollar Amount Flag
data["amount"] = data["debit_amount"].fillna(0) + data["credit_amount"].fillna(0)
data["flag_round_dollar"] = (data["amount"] % 1 == 0) & (data["amount"] >= 1000)

# Test 4: Unusual Account Combination Flag
account_types_by_entry = data.groupby("entry_id")["account_type"].apply(
    lambda types: tuple(sorted(types))
)

normal_combinations = {
    ("Expense", "Liability"),
    ("Asset", "Expense"),
    ("Asset", "Asset"),
}

is_unusual_by_entry = ~account_types_by_entry.isin(normal_combinations)
data["flag_unusual_combo"] = data["entry_id"].map(is_unusual_by_entry)

# Test 5: Duplicate Entry Flag (excludes recurring monthly entries via date proximity)
duplicate_check = data.groupby("entry_id").agg(
    preparer=("preparer", "first"),
    accounts=("account", lambda x: tuple(sorted(x))),
    amount=("amount", "sum"),
    date=("date", "first")
).reset_index()

duplicate_check["flag_duplicate"] = False

for i, row_a in duplicate_check.iterrows():
    for j, row_b in duplicate_check.iterrows():
        if i >= j:
            continue
        same_details = (
            row_a["preparer"] == row_b["preparer"]
            and row_a["accounts"] == row_b["accounts"]
            and row_a["amount"] == row_b["amount"]
        )
        close_in_time = abs((row_a["date"] - row_b["date"]).days) <= 7
        if same_details and close_in_time:
            duplicate_check.loc[i, "flag_duplicate"] = True
            duplicate_check.loc[j, "flag_duplicate"] = True

data = data.merge(duplicate_check[["entry_id", "flag_duplicate"]], on="entry_id")

# Test 6: Period-End Posting Flag
data["month_end"] = data["date"] + pd.offsets.MonthEnd(0)
data["days_to_month_end"] = (data["month_end"] - data["date"]).dt.days
data["flag_period_end"] = data["days_to_month_end"] <= 1

print(data[["entry_id", "date", "flag_manual", "flag_weekend", "flag_round_dollar", "flag_unusual_combo", "flag_duplicate", "flag_period_end"]])