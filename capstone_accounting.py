from pathlib import Path

import matplotlib.pyplot as plt

import pandas as pd

# 1. LOAD
data_file = Path(__file__).resolve().parent / "data" / "capstone_accounting.csv"
df = pd.read_csv(data_file)

print("Raw shape (rows, columns):", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nColumn types:")
df.info()

print("\nMissing values per column:")
print(df.isna().sum())

print("\nNumeric summary:")
print(df.describe())

print("\nExact duplicate rows:", df.duplicated().sum())

print("\nExpense categories:")
print(df["Expense Category"].value_counts(dropna=False))

# Module 13 — Raw data inspection
# The ledger has 5,000 rows and 8 columns.
# Column names use capitals and spaces, so I will standardize them.
# Invoice Date has 29 blanks. I will check for mixed formats and invalid dates.
# Department has 103 blanks. I will label them "Unknown."
# Days To Pay has 96 blanks and a maximum of 9,999.
# I will exclude missing and invalid payment times from the late-payment rate.
# Amount is stored as text with dollar signs and sometimes commas.
# I will convert it to numbers and keep negative amounts as vendor credits.
# Expense Category has inconsistent capitalization, extra spaces, and typos.
# I will fix "office suplies" to "Office Supplies" and "Sofware" to "Software."
# I found 40 exact duplicate rows. I will count the extra copies for my
# duplicate-invoice analysis and remove them from spending and payment totals.

# 2. CLEAN

# Use lowercase column names with underscores so they are easy to reference.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Save the extra copies for the duplicate-invoice question.
# Keep one copy of each row so spending and payment counts aren't inflated.
duplicate_invoices = df.loc[df.duplicated()].copy()
df = df.drop_duplicates().copy()

# Parse both date formats and leave invalid dates blank.
# These rows can still be used for analyses that don't need invoice dates.
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"], format="mixed", errors="coerce"
)

# Convert currency text to numbers. Negative amounts are vendor credits.
for ledger in (df, duplicate_invoices):
    amount_text = ledger["amount"].str.replace("$", "", regex=False)
    amount_text = amount_text.str.replace(",", "", regex=False)
    ledger["amount"] = pd.to_numeric(amount_text, errors="coerce")

# Fix spacing, capitalization, and the two observed category misspellings.
df["expense_category"] = (
    df["expense_category"].str.strip().str.title().replace(
        {"Office Suplies": "Office Supplies", "Sofware": "Software"}
    )
)

# Keep spending with missing department names visible under Unknown.
df["department"] = df["department"].str.strip().fillna("Unknown")
df["department"] = df["department"].replace("", "Unknown")

# Mark 9,999 as missing so it won't be counted as a late payment.
# Keep the invoice itself for spending analysis.
df["days_to_pay"] = df["days_to_pay"].mask(df["days_to_pay"].eq(9999))

print("\nClean shape:", df.shape)
print("Extra duplicate rows removed:", len(duplicate_invoices))
print("Missing or invalid invoice dates:", df["invoice_date"].isna().sum())
print("Missing or invalid payment times:", df["days_to_pay"].isna().sum())
print("\nClean expense categories:")
print(df["expense_category"].value_counts())
# 3. DERIVED COLUMNS
# Convert terms like "Net 30" into the number of days allowed.
df["days_allowed"] = df["payment_terms"].str.strip().str.lower().map(
    {"net 15": 15, "net 30": 30, "net 60": 60}
)

# Use positive invoices with known payment times and terms.
payments = df.loc[
    df["amount"].gt(0)
    & df["days_to_pay"].notna()
    & df["days_allowed"].notna()
].copy()

# An invoice is late only if it took longer than the allowed time.
payments["paid_late"] = payments["days_to_pay"] > payments["days_allowed"]

# 4. DESCRIPTIVE SUMMARY
print("\nClean numeric summary:")
print(df[["amount", "days_to_pay"]].describe())

# 5. BUSINESS QUESTION 1
# Which payment terms had the highest percentage of late payments?
late_summary = payments.groupby("days_allowed")["paid_late"].agg(
    total_invoices="size", late_invoices="sum"
)
late_summary["late_percent"] = (
    100 * late_summary["late_invoices"] / late_summary["total_invoices"]
).round(2)

print("\nLate payments by terms:")
print(late_summary)
charts_folder = data_file.parent.parent / "charts"
charts_folder.mkdir(exist_ok=True)

term_labels = [f"Net {days}" for days in late_summary.index]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(term_labels, late_summary["late_percent"], color="#2563A6")
ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.set_title("Late-Payment Rate by Invoice Terms")
ax.set_xlabel("Payment terms")
ax.set_ylabel("Invoices paid late (%)")
ax.set_ylim(0, 60)

fig.tight_layout()
fig.savefig(charts_folder / "late_payments_by_terms.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Net 15 had the highest late-payment rate at 50.91%,
# compared with 27.97% for Net 30 and 25.84% for Net 60.

# 6. BUSINESS QUESTION 2
# Which department spent the most after vendor credits?
# Negative amounts reduce spending because they are vendor credits.
department_spending = (
    df.groupby("department")["amount"].sum().sort_values(ascending=False)
)

print("\nNet spending by department:")
print(department_spending.to_string(float_format=lambda amount: f"${amount:,.2f}"))

# Show spending in millions so the chart labels are easy to read.
spending_millions = department_spending / 1_000_000

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(spending_millions.index, spending_millions, color="#2563A6")
ax.invert_yaxis()
ax.bar_label(bars, fmt="$%.2fM", padding=4)
ax.set_xlim(0, spending_millions.max() * 1.2)
ax.set_title("Net Spending by Department After Vendor Credits")
ax.set_xlabel("Net spending (millions of dollars)")
ax.set_ylabel("Department")

fig.tight_layout()
fig.savefig(charts_folder / "net_spending_by_department.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Information Technology led with $4.93 million in net spending,
# about $1.09 million more than Marketing.

# 7. BUSINESS QUESTION 3
# Which vendor had the most duplicate invoice entries?
# Count the extra copies saved during cleaning.
duplicate_counts = duplicate_invoices["vendor"].value_counts()

print("\nExtra duplicate invoice entries by vendor:")
print(duplicate_counts.to_string())

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(duplicate_counts.index, duplicate_counts, color="#2563A6")
ax.invert_yaxis()
ax.bar_label(bars, padding=4)
ax.set_xlim(0, duplicate_counts.max() + 2)
ax.set_title("Duplicate Invoice Entries by Vendor")
ax.set_xlabel("Number of extra duplicate entries")
ax.set_ylabel("Vendor")
ax.xaxis.get_major_locator().set_params(integer=True)

fig.tight_layout()
fig.savefig(charts_folder / "duplicate_invoices_by_vendor.png",
            dpi=150, bbox_inches="tight")
plt.show()

# Finding: Skyway Air Partners had 7 of the 40 extra duplicate entries
# (17.5%), the most of any vendor. Three vendors tied for second with 4 each.
# 8. SAVE CLEAN DATA
clean_file = data_file.parent / "clean_data.csv"
df.to_csv(clean_file, index=False)
print("\nClean data saved to:", clean_file)