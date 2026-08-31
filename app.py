import streamlit as st
import pandas as pd
import io
import anthropic

st.title("Journal Entry Testing Tool")
st.write("Upload a journal entry file to run automated risk analysis.")

uploaded_file = st.file_uploader("Upload journal entries (CSV)", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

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
    grouped = duplicate_check.groupby(["preparer", "accounts", "amount"])
    for _, group in grouped:
        if len(group) < 2:
            continue
        indices = group.index.tolist()
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                i, j = indices[a], indices[b]
                date_a = duplicate_check.loc[i, "date"]
                date_b = duplicate_check.loc[j, "date"]
                if abs((date_a - date_b).days) <= 7:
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

    account_stats = data.groupby("account")["amount"].agg(["mean", "std"]).reset_index()
    account_stats.columns = ["account", "account_mean", "account_std"]
    data = data.merge(account_stats, on="account")
    data["flag_statistical_outlier"] = (
        (data["account_std"] > 0) &
        ((data["amount"] - data["account_mean"]).abs() > 2 * data["account_std"])
    )

    entry_totals = data.groupby("entry_id").apply(
        lambda g: pd.Series({
            "total_debit": pd.to_numeric(g["debit_amount"], errors="coerce").fillna(0).sum(),
            "total_credit": pd.to_numeric(g["credit_amount"], errors="coerce").fillna(0).sum(),
        }),
        include_groups=False
    ).reset_index()
    entry_totals["flag_unbalanced"] = (entry_totals["total_debit"] - entry_totals["total_credit"]).abs() > 0.01
    data = data.merge(entry_totals[["entry_id", "flag_unbalanced"]], on="entry_id")

    # Recurring Pattern Detection (reduces false positives on routine scheduled entries)
    recurring_groups = data.groupby("entry_id").agg(
        preparer=("preparer", "first"),
        accounts=("account", lambda x: tuple(sorted(x))),
        month=("date", lambda x: x.iloc[0].month)
    ).reset_index()
    months_per_group = recurring_groups.groupby(["preparer", "accounts"])["month"].nunique().reset_index()
    months_per_group.columns = ["preparer", "accounts", "distinct_months"]
    recurring_groups = recurring_groups.merge(months_per_group, on=["preparer", "accounts"])
    recurring_groups["flag_recurring"] = recurring_groups["distinct_months"] >= 6
    data = data.merge(recurring_groups[["entry_id", "flag_recurring"]], on="entry_id")

    data["risk_score_raw"] = (
        data["flag_manual"] * 10 +
        data["flag_weekend"] * 15 +
        data["flag_after_hours"] * 15 +
        data["flag_round_dollar"] * 15 +
        data["flag_period_end"] * 20 +
        data["flag_statistical_outlier"] * 25 +
        data["flag_unusual_combo"] * 30 +
        data["flag_duplicate"] * 30
    )

    data["risk_score"] = data.apply(
        lambda r: max(0, r["risk_score_raw"] - 20) if r["flag_recurring"] else r["risk_score_raw"],
        axis=1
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

    st.subheader("Filter Results")
    tier_options = st.multiselect(
        "Show entries with risk tier:",
        options=["High", "Medium", "Low", "Data Error"],
        default=["High", "Medium", "Low", "Data Error"]
    )
    filtered_data = data[data["risk_tier"].isin(tier_options)]

    st.subheader("Results")
    st.write(f"Showing {len(filtered_data)} of {len(data)} entries")
    st.dataframe(filtered_data[["entry_id", "date", "preparer", "amount", "risk_score", "risk_tier"]])

    st.subheader("Investigate a Specific Entry")
    if len(filtered_data) == 0:
        st.warning("No entries match the current filter. Adjust the filter above to investigate specific entries.")
    else:
        selected_entry = st.selectbox("Select an entry to investigate:", filtered_data["entry_id"].unique())

        entry_detail = data[data["entry_id"] == selected_entry]

        st.write("**Entry Details:**")
        st.dataframe(entry_detail[["entry_id", "line_number", "date", "time", "preparer", "account", "account_type", "debit_amount", "credit_amount", "description"]])

        st.write("**Why this entry was flagged (calculated facts):**")
        flags_fired = []
        row = entry_detail.iloc[0]
        if row["flag_unbalanced"]:
            flags_fired.append("Entry does NOT balance (debits ≠ credits) — DATA ERROR, review before relying on other flags")
        if row["flag_manual"]:
            flags_fired.append("Manual entry (not system-generated)")
        if row["flag_weekend"]:
            flags_fired.append("Posted on a weekend")
        if row["flag_after_hours"]:
            flags_fired.append("Posted after business hours")
        if row["flag_round_dollar"]:
            flags_fired.append("Round-dollar amount")
        if row["flag_period_end"]:
            flags_fired.append("Posted near period-end")
        if row["flag_statistical_outlier"]:
            flags_fired.append(f"Unusually large for this account (avg for {row['account']} is ${row['account_mean']:,.2f})")
        if row["flag_unusual_combo"]:
            flags_fired.append("Unusual account combination")
        if row["flag_duplicate"]:
            flags_fired.append("Possible duplicate entry")
        if row["flag_recurring"]:
            flags_fired.append("Note: identified as a recurring scheduled entry (same preparer/accounts across 6+ months) — score discounted by 20 points")

        if flags_fired:
            for flag in flags_fired:
                st.write(f"- {flag}")
        else:
            st.write("No risk flags triggered.")

        st.write(f"**Total Risk Score:** {row['risk_score']} ({row['risk_tier']})")

        st.subheader("AI-Generated Explanation")
        st.caption("The following text is generated by an AI model. It is an interpretation, not a calculated fact, and requires human review.")

        if flags_fired:
            if st.button("Generate AI Explanation"):
                client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])

                accounts_involved = ", ".join(entry_detail["account"].unique())
                prompt = f"""You are assisting an auditor reviewing a flagged journal entry.

Entry ID: {selected_entry}
Date: {row['date'].date()}
Preparer: {row['preparer']}
Accounts: {accounts_involved}
Amount: ${row['amount']:,.2f}
Description: {row['description']}

This entry was flagged for the following reasons:
{chr(10).join('- ' + f for f in flags_fired)}

Write a brief, plain-English explanation (2-3 sentences) of why this combination of factors is worth an auditor's attention. Then suggest one specific follow-up question the auditor could ask the preparer. Do not invent any facts not provided above. Do not state or imply that fraud has occurred, only that this warrants review."""

                with st.spinner("Generating explanation..."):
                    message = client.messages.create(
                        model="claude-sonnet-4-5",
                        max_tokens=300,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    explanation = message.content[0].text
                st.info(explanation)
        else:
            st.write("No flags triggered — AI explanation not applicable.")

        st.subheader("Export Results")
        output = io.BytesIO()
        filtered_data[["entry_id", "date", "preparer", "amount", "risk_score", "risk_tier"]].to_excel(output, index=False, sheet_name="JET Results")
        output.seek(0)

        st.download_button(
            label="Download Results as Excel",
            data=output,
            file_name="jet_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
else:
    st.info("Please upload a CSV file to begin analysis.")