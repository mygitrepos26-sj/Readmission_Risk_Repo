
import os
import re
import time
import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION: CHANGE ONLY THIS BLOCK FOR EACH PARAMETER
# ============================================================


LAB_CONFIG = {
    "name": "Magnesium",
    "labels": [
        "Magnesium",
        "Magnesium, Serum",
        "Magnesium, Blood",
        "Mg",
        "Magnesium :: Blood"
    ],
    "valid_units": ["mmol/L","mg/dl"],
    "aggregation": "distance",
    "low_norm": 1.7,
    "high_norm": 2.4
}


# ============================================================
# 2. FILE PATHS
# ============================================================

ADMISSION_FILE = "MIMICIII_readmission_HADM_IDs.xlsx"

CHARTEVENTS_FILE = "chartevents_rem.csv"
LABEVENTS_FILE = "labevents.csv"

OUTPUT_BASE_DIR = "structured_parameters"


# ============================================================
# 3. PROCESSING CONFIGURATION
# ============================================================

CHUNK_SIZE = 1_000_000

OUTPUT_COLUMNS = [
    "ROW_ID",
    "SUBJECT_ID",
    "HADM_ID",
    "ICUSTAY_ID",
    "ITEMID",
    "CHARTTIME",
    "STORETIME",
    "VALUE",
    "VALUENUM",
    "VALUEUOM",
    "LABEL",
    "SOURCE"
]


# Count extracted observations separately by source
extracted_counts = {
    "CHARTEVENTS": 0,
    "LABEVENTS": 0
}


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value).strip().lower()
    )


def get_daywise_filename(parameter_name):

    return (
        f"daywise_{parameter_name.lower().replace(' ', '_')}.xlsx"
    )


def get_observation_filename(parameter_name):

    return (
        f"observations_{parameter_name.lower().replace(' ', '_')}.csv"
    )


def calculate_deviation(values, config):

    low = config["low_norm"]
    high = config["high_norm"]

    return np.maximum(
        np.maximum(low - values, values - high),
        0
    )


def select_worst_observation(df, config):

    """
    Select the worst observation for each HADM_ID and DAY_NO.

    Supported aggregation:
        distance : farthest from normal range
        max      : highest value
        min      : lowest value

    Ties are resolved using the latest CHARTTIME.
    """

    aggregation = config["aggregation"]

    df = df.copy()

    df["VALUENUM"] = pd.to_numeric(
        df["VALUENUM"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["VALUENUM"]
    )

    if aggregation == "distance":

        df["SEVERITY"] = calculate_deviation(
            df["VALUENUM"],
            config
        )

    elif aggregation == "max":

        df["SEVERITY"] = df["VALUENUM"]

    elif aggregation == "min":

        df["SEVERITY"] = -df["VALUENUM"]

    else:

        raise ValueError(
            f"Unsupported aggregation: {aggregation}"
        )

    # Highest severity first.
    # If tied, choose the latest observation.
    df = df.sort_values(
        by=[
            "HADM_ID",
            "DAY_NO",
            "SEVERITY",
            "CHARTTIME"
        ],
        ascending=[
            True,
            True,
            False,
            False
        ]
    )

    worst_df = df.drop_duplicates(
        subset=["HADM_ID", "DAY_NO"],
        keep="first"
    )

    return worst_df


# ============================================================
# 5. LOAD ADMISSION INFORMATION
# ============================================================

print("Loading admission information...")

admissions = pd.read_excel(
    ADMISSION_FILE
)

admissions["HADM_ID"] = pd.to_numeric(
    admissions["HADM_ID"],
    errors="coerce"
)

admissions = admissions.dropna(
    subset=[
        "HADM_ID",
        "ADMITTIME",
        "DISCHTIME"
    ]
)

admissions["HADM_ID"] = (
    admissions["HADM_ID"].astype("int64")
)

admissions["ADMITTIME"] = pd.to_datetime(
    admissions["ADMITTIME"],
    errors="coerce"
)

admissions["DISCHTIME"] = pd.to_datetime(
    admissions["DISCHTIME"],
    errors="coerce"
)

admissions = admissions.dropna(
    subset=[
        "ADMITTIME",
        "DISCHTIME"
    ]
)

# Actual LOS in days
admissions["LOS"] = (
    admissions["DISCHTIME"]
    - admissions["ADMITTIME"]
).dt.total_seconds() / 86400

# Number of calendar days in admission
admissions["TOTAL_DAYS"] = (
    admissions["DISCHTIME"].dt.normalize()
    - admissions["ADMITTIME"].dt.normalize()
).dt.days + 1

# Keep one row per admission
admissions = admissions.drop_duplicates(
    subset=["HADM_ID"]
).copy()

target_hadm_ids = set(
    admissions["HADM_ID"].tolist()
)

admission_lookup = admissions.set_index(
    "HADM_ID"
)[
    [
        "ADMITTIME",
        "DISCHTIME",
        "LOS",
        "TOTAL_DAYS"
    ]
]

MAX_DAYS = int(
    admissions["TOTAL_DAYS"].max()
)

print(f"Admissions: {len(admissions):,}")
print(f"Maximum calendar days: {MAX_DAYS}")


# ============================================================
# 6. PREPARE LABEL AND UNIT MATCHING
# ============================================================

labels = LAB_CONFIG["labels"]

if isinstance(labels, dict):

    label_to_component = {}

    for component, component_labels in labels.items():

        for label in component_labels:

            normalized_label = normalize_text(label)

            label_to_component[
                normalized_label
            ] = component

    valid_labels = set(
        label_to_component.keys()
    )

else:

    label_to_component = None

    valid_labels = {
        normalize_text(label)
        for label in labels
    }


valid_units = {
    normalize_text(unit)
    for unit in LAB_CONFIG["valid_units"]
}


# ============================================================
# 7. CREATE OUTPUT DIRECTORY
# ============================================================

parameter_name = (
    LAB_CONFIG["name"].lower().replace(" ", "_")
)

OUTPUT_DIR = os.path.join(
    OUTPUT_BASE_DIR,
    parameter_name
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OBSERVATION_FILE = os.path.join(
    OUTPUT_DIR,
    get_observation_filename(LAB_CONFIG["name"])
)

DAYWISE_FILE = os.path.join(
    OUTPUT_DIR,
    get_daywise_filename(LAB_CONFIG["name"])
)

# Remove previous observation output
if os.path.exists(OBSERVATION_FILE):

    os.remove(OBSERVATION_FILE)


# ============================================================
# 8. COMMON CHUNK PROCESSING FUNCTION
# ============================================================

def process_chunk(chunk, source, first_chunk):

    """
    Process one chunk from CHARTEVENTS or LABEVENTS.
    """

    required_columns = [
        "HADM_ID",
        "CHARTTIME",
        "VALUE",
        "VALUENUM",
        "VALUEUOM",
        "LABEL"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in chunk.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{source} is missing required columns: "
            f"{missing_columns}"
        )

    # --------------------------------------------------------
    # A. Filter target admissions
    # --------------------------------------------------------

    chunk["HADM_ID"] = pd.to_numeric(
        chunk["HADM_ID"],
        errors="coerce"
    )

    chunk = chunk.dropna(
        subset=["HADM_ID"]
    )

    if chunk.empty:
        return first_chunk

    chunk["HADM_ID"] = (
        chunk["HADM_ID"].astype("int64")
    )

    chunk = chunk[
        chunk["HADM_ID"].isin(target_hadm_ids)
    ].copy()

    if chunk.empty:
        return first_chunk

    # --------------------------------------------------------
    # B. Match labels
    # --------------------------------------------------------

    chunk["LABEL_NORMALIZED"] = (
        chunk["LABEL"].map(normalize_text)
    )

    chunk = chunk[
        chunk["LABEL_NORMALIZED"].isin(valid_labels)
    ].copy()

    if chunk.empty:
        return first_chunk

    # --------------------------------------------------------
    # C. Match units
    # --------------------------------------------------------

    chunk["UNIT_NORMALIZED"] = (
        chunk["VALUEUOM"].map(normalize_text)
    )

    chunk = chunk[
        chunk["UNIT_NORMALIZED"].isin(valid_units)
    ].copy()

    if chunk.empty:
        return first_chunk

    # --------------------------------------------------------
    # D. Convert values and timestamps
    # --------------------------------------------------------

    chunk["VALUENUM"] = pd.to_numeric(
        chunk["VALUENUM"],
        errors="coerce"
    )

    chunk["CHARTTIME"] = pd.to_datetime(
        chunk["CHARTTIME"],
        errors="coerce"
    )

    chunk = chunk.dropna(
        subset=[
            "VALUENUM",
            "CHARTTIME"
        ]
    )

    if chunk.empty:
        return first_chunk

    # --------------------------------------------------------
    # E. Attach admission metadata
    # --------------------------------------------------------

    chunk = chunk.merge(
        admission_lookup,
        left_on="HADM_ID",
        right_index=True,
        how="inner"
    )

    # --------------------------------------------------------
    # F. Keep observations within admission period
    # --------------------------------------------------------

    chunk = chunk[
        (chunk["CHARTTIME"] >= chunk["ADMITTIME"])
        &
        (chunk["CHARTTIME"] <= chunk["DISCHTIME"])
    ].copy()

    if chunk.empty:
        return first_chunk

    # --------------------------------------------------------
    # G. Preserve component information if applicable
    # --------------------------------------------------------

    if label_to_component is not None:

        chunk["COMPONENT"] = (
            chunk["LABEL_NORMALIZED"].map(
                label_to_component
            )
        )

    else:

        chunk["COMPONENT"] = LAB_CONFIG["name"]

    # --------------------------------------------------------
    # H. Add source information
    # --------------------------------------------------------

    chunk["SOURCE"] = source

    # --------------------------------------------------------
    # I. Count extracted observations
    # --------------------------------------------------------

    extracted_counts[source] += len(chunk)

    # --------------------------------------------------------
    # J. Remove temporary/admission columns
    # --------------------------------------------------------

    chunk = chunk.drop(
        columns=[
            "ADMITTIME",
            "DISCHTIME",
            "LOS",
            "TOTAL_DAYS",
            "LABEL_NORMALIZED",
            "UNIT_NORMALIZED"
        ],
        errors="ignore"
    )

    # --------------------------------------------------------
    # K. Ensure consistent output schema
    # --------------------------------------------------------

    for col in OUTPUT_COLUMNS:

        if col not in chunk.columns:
            chunk[col] = np.nan

    output_columns = (
        OUTPUT_COLUMNS + ["COMPONENT"]
    )

    chunk = chunk[output_columns]

    # --------------------------------------------------------
    # L. Append to extracted observations CSV
    # --------------------------------------------------------

    chunk.to_csv(
        OBSERVATION_FILE,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    return False


# ============================================================
# 9. PROCESS CHARTEVENTS_REM.CSV
# ============================================================

total_start_time = time.time()

print("\nProcessing CHARTEVENTS_REM...")

first_chunk = True
chunk_number = 0

for chunk in pd.read_csv(
    CHARTEVENTS_FILE,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    chunk_number += 1

    first_chunk = process_chunk(
        chunk,
        source="CHARTEVENTS",
        first_chunk=first_chunk
    )

    if chunk_number % 10 == 0:

        print(
            f"CHARTEVENTS chunks processed: "
            f"{chunk_number}"
        )


print("\nCHARTEVENTS processing completed.")

print(
    "Observations extracted from CHARTEVENTS:",
    f"{extracted_counts['CHARTEVENTS']:,}"
)


# ============================================================
# 10. PROCESS LABEVENTS.CSV
# ============================================================

print("\nProcessing LABEVENTS...")

chunk_number = 0

for chunk in pd.read_csv(
    LABEVENTS_FILE,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    chunk_number += 1

    first_chunk = process_chunk(
        chunk,
        source="LABEVENTS",
        first_chunk=first_chunk
    )

    if chunk_number % 5 == 0:

        print(
            f"LABEVENTS chunks processed: "
            f"{chunk_number}"
        )


print("\nLABEVENTS processing completed.")

print(
    "Observations extracted from LABEVENTS:",
    f"{extracted_counts['LABEVENTS']:,}"
)


# ============================================================
# 11. PRINT EXTRACTION COUNTS
# ============================================================

total_observations = (
    extracted_counts["CHARTEVENTS"]
    + extracted_counts["LABEVENTS"]
)

print("\n==========================================")
print("EXTRACTION COUNT")
print("==========================================")

print(
    f"CHARTEVENTS observations: "
    f"{extracted_counts['CHARTEVENTS']:,}"
)

print(
    f"LABEVENTS observations: "
    f"{extracted_counts['LABEVENTS']:,}"
)

print(
    f"TOTAL observations: "
    f"{total_observations:,}"
)

print("==========================================")


if total_observations == 0:

    raise RuntimeError(
        "No observations were extracted. "
        "Check LABEL and VALUEUOM configurations."
    )


# ============================================================
# 12. ASSIGN CALENDAR DAY NUMBER
# ============================================================

print("\nAssigning admission-day numbers...")

observations = pd.read_csv(
    OBSERVATION_FILE,
    low_memory=False
)

observations["HADM_ID"] = pd.to_numeric(
    observations["HADM_ID"],
    errors="coerce"
).astype("Int64")

observations["CHARTTIME"] = pd.to_datetime(
    observations["CHARTTIME"],
    errors="coerce"
)

observations["VALUENUM"] = pd.to_numeric(
    observations["VALUENUM"],
    errors="coerce"
)

observations = observations.dropna(
    subset=[
        "HADM_ID",
        "CHARTTIME",
        "VALUENUM"
    ]
).copy()

observations["HADM_ID"] = (
    observations["HADM_ID"].astype("int64")
)

# Attach admission start date
observations = observations.merge(
    admissions[
        ["HADM_ID", "ADMITTIME"]
    ],
    on="HADM_ID",
    how="inner"
)

# Day 1 = calendar date of admission
observations["DAY_NO"] = (
    observations["CHARTTIME"].dt.normalize()
    - observations["ADMITTIME"].dt.normalize()
).dt.days + 1

# Keep valid admission days
observations = observations[
    (observations["DAY_NO"] >= 1)
    &
    (observations["DAY_NO"] <= MAX_DAYS)
].copy()


# ============================================================
# 13. SELECT WORST-OF-DAY OBSERVATION
# ============================================================

print("\nSelecting worst-of-day observations...")

worst_df = select_worst_observation(
    observations,
    LAB_CONFIG
)

print(
    f"Worst-of-day observations: "
    f"{len(worst_df):,}"
)


# ============================================================
# 14. CREATE DAYWISE DATAFRAME
# ============================================================

print("\nCreating daywise dataframe...")

day_columns = [
    f"Day_{i}"
    for i in range(1, MAX_DAYS + 1)
]

# Initialize output with all target admissions
daywise_df = admissions[
    [
        "HADM_ID",
        "LOS",
        "TOTAL_DAYS"
    ]
].copy()

# Initialize all day columns as missing
for col in day_columns:

    daywise_df[col] = "$$"

# Days after discharge should be blank
for idx, row in daywise_df.iterrows():

    total_days = int(row["TOTAL_DAYS"])

    if total_days < MAX_DAYS:

        for day in range(
            total_days + 1,
            MAX_DAYS + 1
        ):

            daywise_df.at[
                idx,
                f"Day_{day}"
            ] = ""

# Insert selected worst-of-day values
for _, row in worst_df.iterrows():

    hadm_id = int(row["HADM_ID"])
    day_no = int(row["DAY_NO"])

    column_name = f"Day_{day_no}"

    mask = (
        daywise_df["HADM_ID"] == hadm_id
    )

    daywise_df.loc[
        mask,
        column_name
    ] = row["VALUENUM"]


# Remove helper column
daywise_df = daywise_df.drop(
    columns=["TOTAL_DAYS"]
)


# ============================================================
# 15. SAVE FINAL DAYWISE EXCEL
# ============================================================

daywise_df.to_excel(
    DAYWISE_FILE,
    index=False
)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("CREATININE EXTRACTION COMPLETED")
print("==========================================")

print(f"Parameter: {LAB_CONFIG['name']}")
print(f"Aggregation: {LAB_CONFIG['aggregation']}")

print(f"Admissions: {len(daywise_df):,}")

print(
    f"CHARTEVENTS observations: "
    f"{extracted_counts['CHARTEVENTS']:,}"
)

print(
    f"LABEVENTS observations: "
    f"{extracted_counts['LABEVENTS']:,}"
)

print(
    f"Total observations: "
    f"{total_observations:,}"
)

print(f"\nObservation file:\n{OBSERVATION_FILE}")

print(f"\nDaywise file:\n{DAYWISE_FILE}")

print(
    "\nOutput directory:",
    os.path.abspath(OUTPUT_DIR)
)

print(
    f"\nTotal execution time: "
    f"{(time.time() - total_start_time) / 60:.2f} minutes"
)

print("==========================================")

