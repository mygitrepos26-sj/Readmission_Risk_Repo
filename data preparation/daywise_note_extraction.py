import pandas as pd


import pandas as pd
from collections import defaultdict
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


# Load only CATEGORY column
notes = pd.read_csv(
    "NOTEEVENTS.csv",
    usecols=["CATEGORY"]
)

# Count records in each category
category_counts = notes["CATEGORY"].value_counts()

print("Available note categories and counts:\n")
print(category_counts)

# Save category counts to Excel
category_counts.to_excel("NOTEEVENTS_category_counts.xlsx")

print("\nSaved to NOTEEVENTS_category_counts.xlsx")


# ==================================================
# 1. Load final admission cohort
# ==================================================

cohort = pd.read_excel("MIMICIII_readmission_cohort_final.xlsx")

cohort["ADMITTIME"] = pd.to_datetime(cohort["ADMITTIME"])
cohort["DISCHTIME"] = pd.to_datetime(cohort["DISCHTIME"])

cohort = cohort.drop_duplicates(subset="HADM_ID").copy()

# Calculate LOS = (DISCHTIME - ADMITTIME) + 1
cohort["LOS"] = (
    (cohort["DISCHTIME"].dt.normalize()
     - cohort["ADMITTIME"].dt.normalize()).dt.days + 1
)

# Create dictionaries for faster lookup
admission_dates = cohort.set_index("HADM_ID")["ADMITTIME"].dt.normalize()
los_dict = cohort.set_index("HADM_ID")["LOS"].to_dict()


# ==================================================
# 2. Load nursing notes
# ==================================================

notes = pd.read_csv(
    "NOTEEVENTS.csv",
    usecols=["HADM_ID", "CATEGORY", "CHARTDATE", "TEXT"]
)

# Consider Nursing and Nursing/other
notes = notes[
    notes["CATEGORY"].isin(["Nursing", "Nursing/other"])
].copy()

notes["CHARTDATE"] = pd.to_datetime(
    notes["CHARTDATE"], errors="coerce"
)

# Keep notes belonging to cohort admissions
notes = notes[
    notes["HADM_ID"].isin(cohort["HADM_ID"])
].copy()

notes = notes.dropna(
    subset=["HADM_ID", "CHARTDATE", "TEXT"]
)

print("Total nursing notes:", len(notes))


# ==================================================
# 3. Group notes by admission and day
# ==================================================

nursing_notes = defaultdict(list)

for index, row in enumerate(notes.itertuples(index=False), start=1):

    hadm_id = row.HADM_ID
    admit_date = admission_dates.get(hadm_id)

    if pd.isna(admit_date):
        continue

    # Admission date = Day 1
    day = (row.CHARTDATE.normalize() - admit_date).days + 1

    los = int(los_dict[hadm_id])

    if 1 <= day <= los:
        nursing_notes[(hadm_id, day)].append(str(row.TEXT))

    # Progress tracking
    if index % 100000 == 0 or index == len(notes):
        print(f"Processed notes: {index}/{len(notes)}")


# ==================================================
# 4. Create daywise nursing note dataset
# ==================================================

max_los = int(cohort["LOS"].max())

results = []

for index, row in enumerate(cohort.itertuples(index=False), start=1):

    hadm_id = row.HADM_ID
    los = int(row.LOS)

    record = {
        "HADM_ID": hadm_id,
        "LOS": los
    }

    for day in range(1, max_los + 1):

        if day > los:
            record[f"Day_{day}"] = ""

        elif (hadm_id, day) in nursing_notes:
            record[f"Day_{day}"] = "\n".join(
                nursing_notes[(hadm_id, day)]
            )

        else:
            record[f"Day_{day}"] = "$$"

    results.append(record)

    # Progress tracking
    if index % 100 == 0 or index == len(cohort):
        print(f"Processed admissions: {index}/{len(cohort)}")


# ==================================================
# 5. Create DataFrame
# ==================================================

output_df = pd.DataFrame(results)


# ==================================================
# 6. Clean Excel-illegal characters
# ==================================================

def clean_excel_text(value):

    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub("", value)

    return value


for col in output_df.columns:
    if output_df[col].dtype == "object":
        output_df[col] = output_df[col].apply(clean_excel_text)


# ==================================================
# 7. Save Excel file
# ==================================================

output_file = "MIMICIII_daywise_nursing_notes.xlsx"

output_df.to_excel(output_file, index=False)

print("\nExtraction completed successfully!")
print("Total admissions:", len(output_df))
print("Maximum LOS:", max_los)
print("Output file:", output_file)

