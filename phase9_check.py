import pandas as pd

data = pd.read_csv("test_cases.csv")

data["flag_manual"] = data["source"] == "Manual"

data["date"] = pd.to_datetime(data["date"])
data["flag_weekend"] = data["date"].dt.dayofweek >= 5

data["amount"] = pd.to_numeric(data["debit_amount"], errors="coerce").fillna(0) + pd.to_numeric(data["credit_amount"], errors="coerce").fillna(0)
data["flag_round_dollar"] = (data["amount"] % 1 == 0) & (data["amount"] >= 1000)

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

data["month_end"] = data["date"] + pd.offsets.MonthEnd(0)
data["days_to_month_end"] = (data["month_end"] - data["date"]).dt.days
data["flag_period_end"] = data["days_to_month_end"] <= 1

data["time_parsed"] = pd.to_datetime(data["time"], format="%H:%M", errors="coerce").dt.time
data["flag_after_hours"] = data["time_parsed"].apply(
    lambda t: (t < pd.to_datetime("07:00", format="%H:%M").time() or t > pd.to_datetime("19:00", format="%H:%M").time()) if pd.notna(t) else False
)

# New Test: Entry Does Not Balance (fundamental data integrity check)
entry_totals = data.groupby("entry_id").apply(
    lambda g: pd.Series({
        "total_debit": pd.to_numeric(g["debit_amount"], errors="coerce").fillna(0).sum(),
        "total_credit": pd.to_numeric(g["credit_amount"], errors="coerce").fillna(0).sum(),
    }),
    include_groups=False
).reset_index()
entry_totals["flag_unbalanced"] = (entry_totals["total_debit"] - entry_totals["total_credit"]).abs() > 0.01
data = data.merge(entry_totals[["entry_id", "flag_unbalanced"]], on="entry_id")

data["risk_score"] = (
    data["flag_manual"] * 10 +
    data["flag_weekend"] * 15 +
    data["flag_after_hours"] * 15 +
    data["flag_round_dollar"] * 15 +
    data["flag_period_end"] * 20 +
    data["flag_unusual_combo"] * 30 +
    data["flag_duplicate"] * 30
)

def score_to_tier(row):
    if row["flag_unbalanced"]:
        return "Data Error"
    elif row["risk_score"] >= 45:
        return "High"
    elif row["risk_score"] >= 20:
        return "Medium"
    else:
        return "Low"

data["risk_tier"] = data.apply(score_to_tier, axis=1)

data.to_csv("test_results.csv", index=False)
print(data[["entry_id", "amount", "flag_unbalanced", "risk_score", "risk_tier"]].to_string(index=False))
