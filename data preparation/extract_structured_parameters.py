
import pandas as pd
from pathlib import Path


# =====================================================
# 1. CONFIGURATION
# =====================================================

CHART_FILE = "chartevents.csv"
ADMISSIONS_FILE = "MIMICIII_readmission_HADM_IDs.xlsx"

parameter_name = "fio2"

label_names = [
    "FIO2",
    "FiO2 Set",
    "FiO2 (Analyzed)"
]

valid_units = [
    "%"
]


CHUNK_SIZE = 500_000

# Output directory
output_dir = Path("structured_parameters") / parameter_name
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / f"chart_{parameter_name}.csv"


# =====================================================
# 2. LOAD TARGET ADMISSIONS
# =====================================================

admissions_df = pd.read_excel(ADMISSIONS_FILE)

admissions_df["HADM_ID"] = pd.to_numeric(
    admissions_df["HADM_ID"], errors="coerce"
)

admissions_df = admissions_df.dropna(
    subset=["HADM_ID"]
).copy()

admissions_df["HADM_ID"] = admissions_df["HADM_ID"].astype("int64")

target_hadm_ids = set(admissions_df["HADM_ID"])

# Admission metadata lookup
admission_metadata = admissions_df[
    ["HADM_ID", "ADMITTIME", "DISCHTIME"]
].copy()

admission_metadata["ADMITTIME"] = pd.to_datetime(
    admission_metadata["ADMITTIME"]
)

admission_metadata["DISCHTIME"] = pd.to_datetime(
    admission_metadata["DISCHTIME"]
)

print("Target admissions:", len(target_hadm_ids))


# =====================================================
# 3. CHUNKWISE EXTRACTION
# =====================================================

columns = [
    "ROW_ID", "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID",
    "ITEMID", "CHARTTIME", "STORETIME", "VALUE",
    "VALUENUM", "VALUEUOM", "WARNING", "ERROR",
    "RESULTSTATUS", "STOPPED", "LABEL"
]

valid_labels = {x.lower().strip() for x in label_names}
valid_units = {x.lower().strip() for x in valid_units}

if output_file.exists():
    output_file.unlink()

total_rows = 0
matched_rows = 0
first_chunk = True

reader = pd.read_csv(
    CHART_FILE,
    usecols=columns,
    chunksize=CHUNK_SIZE,
    low_memory=False
)

for chunk_no, chunk in enumerate(reader, start=1):

    total_rows += len(chunk)

    # Filter target admissions
    chunk["HADM_ID"] = pd.to_numeric(
        chunk["HADM_ID"], errors="coerce"
    )

    chunk = chunk.dropna(subset=["HADM_ID"])

    chunk["HADM_ID"] = chunk["HADM_ID"].astype("int64")

    chunk = chunk[
        chunk["HADM_ID"].isin(target_hadm_ids)
    ]

    if chunk.empty:
        continue

    # Filter labels and units
    label_mask = (
        chunk["LABEL"].astype("string").str.strip().str.lower()
        .isin(valid_labels)
    )

    unit_mask = (
        chunk["VALUEUOM"].astype("string").str.strip().str.lower()
        .isin(valid_units)
    )

    chunk = chunk[label_mask & unit_mask].copy()

    if chunk.empty:
        continue

    # Valid numerical observations
    chunk["VALUENUM"] = pd.to_numeric(
        chunk["VALUENUM"], errors="coerce"
    )

    chunk["CHARTTIME"] = pd.to_datetime(
        chunk["CHARTTIME"], errors="coerce"
    )

    chunk = chunk.dropna(
        subset=["VALUENUM", "CHARTTIME"]
    )

    if chunk.empty:
        continue

    # Attach admission/discharge times internally
    chunk = chunk.merge(
        admission_metadata,
        on="HADM_ID",
        how="inner"
    )

    # Retain observations within admission period
    chunk = chunk[
        (chunk["CHARTTIME"] >= chunk["ADMITTIME"]) &
        (chunk["CHARTTIME"] <= chunk["DISCHTIME"])
    ].copy()

    if chunk.empty:
        continue

    # Remove admission metadata before saving
    chunk = chunk.drop(
        columns=["ADMITTIME", "DISCHTIME"]
    )

    # Save matching records
    chunk.to_csv(
        output_file,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False
    matched_rows += len(chunk)

    print(
        f"Chunk {chunk_no} | "
        f"Processed: {total_rows:,} | "
        f"Extracted: {matched_rows:,}"
    )


# =====================================================
# 4. COMPLETION SUMMARY
# =====================================================

if first_chunk:
    print("No matching observations found.")

    pd.DataFrame(
        columns=columns
    ).to_csv(output_file, index=False)


print("\n========== EXTRACTION COMPLETED ==========")

print("Parameter:", parameter_name)

print("Total rows processed:", f"{total_rows:,}")

print("Total observations extracted:", f"{matched_rows:,}")

print("Output:", output_file)

print("ADMITTIME and DISCHTIME saved: No")

print("==========================================")

