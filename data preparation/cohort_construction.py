
import pandas as pd

# Load data
df = pd.read_csv("ADMISSIONS.csv")

df["ADMITTIME"] = pd.to_datetime(df["ADMITTIME"])
df["DISCHTIME"] = pd.to_datetime(df["DISCHTIME"])

# Sort admissions chronologically
df = df.sort_values(
    ["SUBJECT_ID", "ADMITTIME"]
).reset_index(drop=True)

# Find the next admission using the complete dataset
grouped = df.groupby("SUBJECT_ID")

df["NEXT_HADM_ID"] = grouped["HADM_ID"].shift(-1)
df["NEXT_ADMITTIME"] = grouped["ADMITTIME"].shift(-1)

# Calculate days until next admission
df["DAYS_TO_NEXT_ADMISSION"] = (
    df["NEXT_ADMITTIME"] - df["DISCHTIME"]
).dt.total_seconds() / (24 * 60 * 60)

# Identify patients with invalid chronology
invalid = (
    df["DAYS_TO_NEXT_ADMISSION"].notna()
    & (df["DAYS_TO_NEXT_ADMISSION"] <= 0)
)

invalid_subjects = df.loc[invalid, "SUBJECT_ID"].unique()

# Remove all admissions of patients with invalid chronology
df = df[~df["SUBJECT_ID"].isin(invalid_subjects)].copy()

# Generate 30-day readmission labels
df["READMISSION_30D"] = (
    (df["DAYS_TO_NEXT_ADMISSION"] > 0)
    & (df["DAYS_TO_NEXT_ADMISSION"] <= 30)
).astype(int)

# Exclude only individual admissions with in-hospital death
cohort = df[df["HOSPITAL_EXPIRE_FLAG"] != 1].copy()

# Construct previous admission history
cohort = cohort.sort_values(
    ["SUBJECT_ID", "ADMITTIME"]
).reset_index(drop=True)

cohort["PREV_HADM_IDS"] = (
    cohort.groupby("SUBJECT_ID")["HADM_ID"]
    .transform(lambda x: [
        x.iloc[:i].tolist() for i in range(len(x))
    ])
)

# Save final cohort
cohort.to_excel("MIMICIII_readmission_cohort_final.xlsx", index=False)

# Print statistics
print("Total admissions:", len(cohort))
print("Unique patients:", cohort["SUBJECT_ID"].nunique())
print("\nReadmission distribution:")
print(cohort["READMISSION_30D"].value_counts())
print("\nReadmission percentage:")
print(cohort["READMISSION_30D"].value_counts(normalize=True) * 100)

print("\nInvalid patients excluded:", len(invalid_subjects))
print("Death admissions excluded:", (df["HOSPITAL_EXPIRE_FLAG"] == 1).sum())

print("\nSaved successfully!")




