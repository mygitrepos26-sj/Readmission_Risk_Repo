
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. PARAMETER CONFIGURATION
# ============================================================

CONFIG = {
    "parameter_name": "gcs",

    "labels": {
        "total": ["GCS Total"],
        "eye": ["GCS - Eye Opening"],
        "verbal": ["GCS - Verbal Response"],
        "motor": ["GCS - Motor Response"]
    },

    "valid_units": None,

    "low_norm": 15,
    "high_norm": 15,

    "selection_rule": "minimum",
    "target_value": None,

    "unit_conversion_required": False,
    "unit_conversion": {},

    # Select parameter-specific processing
    "processing_function": "gcs"
}


# ============================================================
# 2. FILE CONFIGURATION
# ============================================================

CHART_FILE = "chartevents.csv"
ADMISSIONS_FILE = "MIMICIII_readmission_HADM_IDs.xlsx"

CHUNK_SIZE = 500_000

parameter_name = CONFIG["parameter_name"]

output_dir = Path("structured_parameters") / parameter_name
output_dir.mkdir(parents=True, exist_ok=True)

chart_output_file = output_dir / f"chart_{parameter_name}.csv"
daywise_output_file = output_dir / f"daywise_{parameter_name}.xlsx"


# ============================================================
# 3. LOAD ADMISSION INFORMATION
# ============================================================

admissions = pd.read_excel(ADMISSIONS_FILE)

admissions["HADM_ID"] = pd.to_numeric(
    admissions["HADM_ID"], errors="coerce"
)

admissions = admissions.dropna(
    subset=["HADM_ID", "ADMITTIME", "DISCHTIME"]
).copy()

admissions["HADM_ID"] = admissions["HADM_ID"].astype("int64")

admissions["ADMITTIME"] = pd.to_datetime(
    admissions["ADMITTIME"]
)

admissions["DISCHTIME"] = pd.to_datetime(
    admissions["DISCHTIME"]
)

# Actual LOS in days
admissions["LOS"] = (
    admissions["DISCHTIME"] - admissions["ADMITTIME"]
).dt.total_seconds() / 86400

# Number of calendar days in the admission
admissions["TOTAL_DAYS"] = (
    admissions["DISCHTIME"].dt.normalize()
    - admissions["ADMITTIME"].dt.normalize()
).dt.days + 1

max_days = int(admissions["TOTAL_DAYS"].max())

# Admission metadata lookup
admission_metadata = admissions[
    ["HADM_ID", "ADMITTIME", "DISCHTIME"]
].copy()

target_hadm_ids = set(admissions["HADM_ID"])

print("\n========== ADMISSION INFORMATION ==========")
print("Total admissions:", len(admissions))
print("Maximum calendar days:", max_days)


# ============================================================
# 4. PREPARE LABEL MAPPING
# ============================================================

# Supports both:
# 1. Flat labels: ["Heart Rate", "HR"]
# 2. Grouped labels: {"total": [...], "eye": [...], ...}

if isinstance(CONFIG["labels"], dict):

    label_to_component = {
        label.lower().strip(): component
        for component, labels in CONFIG["labels"].items()
        for label in labels
    }

else:

    label_to_component = {
        label.lower().strip(): "value"
        for label in CONFIG["labels"]
    }

valid_labels = set(label_to_component.keys())


# ============================================================
# 5. EXTRACT PARAMETER FROM CHARTEVENTS
# ============================================================

columns = [
    "ROW_ID", "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID",
    "ITEMID", "CHARTTIME", "STORETIME", "VALUE",
    "VALUENUM", "VALUEUOM", "WARNING", "ERROR",
    "RESULTSTATUS", "STOPPED", "LABEL"
]

valid_units = CONFIG.get("valid_units")

if valid_units is not None:
    valid_units = {
        x.lower().strip() for x in valid_units
    }

if chart_output_file.exists():
    chart_output_file.unlink()

total_rows = 0
matched_rows = 0
first_chunk = True

reader = pd.read_csv(
    CHART_FILE,
    usecols=columns,
    chunksize=CHUNK_SIZE,
    low_memory=False
)

print("\n========== PARAMETER EXTRACTION ==========")
print("Parameter:", parameter_name)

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

    # Filter labels
    chunk["LABEL_NORMALIZED"] = (
        chunk["LABEL"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    chunk = chunk[
        chunk["LABEL_NORMALIZED"].isin(valid_labels)
    ].copy()

    if chunk.empty:
        continue

    # Identify parameter component
    chunk["COMPONENT"] = chunk["LABEL_NORMALIZED"].map(
        label_to_component
    )

    # Filter units if configured
    if valid_units is not None:

        unit_mask = (
            chunk["VALUEUOM"]
            .astype("string")
            .str.strip()
            .str.lower()
            .isin(valid_units)
        )

        chunk = chunk[unit_mask].copy()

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

    # Attach admission timestamps internally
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

    # Do not save ADMITTIME and DISCHTIME
    chunk = chunk.drop(
        columns=["ADMITTIME", "DISCHTIME"]
    )

    # Remove temporary normalized label
    chunk = chunk.drop(
        columns=["LABEL_NORMALIZED"]
    )

    # Save extracted observations
    chunk.to_csv(
        chart_output_file,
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


# Create empty output if no observations were found
if first_chunk:

    pd.DataFrame(
        columns=columns + ["COMPONENT"]
    ).to_csv(chart_output_file, index=False)


print("\n========== EXTRACTION COMPLETED ==========")
print("Parameter:", parameter_name)
print("Total rows processed:", f"{total_rows:,}")
print("Total observations extracted:", f"{matched_rows:,}")
print("Extracted file:", chart_output_file)
print("ADMITTIME and DISCHTIME saved: No")


# ============================================================
# 6. UNIT CONVERSION FUNCTION
# ============================================================

def convert_units(df, config):

    df = df.copy()

    df["VALUE_STANDARD"] = df["VALUENUM"]

    if not config["unit_conversion_required"]:
        return df

    units = (
        df["VALUEUOM"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    converted = pd.Series(np.nan, index=df.index)

    for unit, function in config["unit_conversion"].items():

        mask = units == unit.lower()

        converted.loc[mask] = function(
            df.loc[mask, "VALUENUM"]
        )

    df["VALUE_STANDARD"] = converted

    return df


# ============================================================
# 7. DEVIATION CALCULATION FUNCTION
# ============================================================

def calculate_deviation(df, config):

    df = df.copy()

    values = df["VALUE_STANDARD"]

    rule = config["selection_rule"]

    if rule == "range_deviation":

        low = config["low_norm"]
        high = config["high_norm"]

        df["DEVIATION"] = np.maximum(
            np.maximum(low - values, values - high),
            0
        )

    elif rule == "maximum":

        df["DEVIATION"] = values

    elif rule == "minimum":

        df["DEVIATION"] = -values

    elif rule == "target_deviation":

        df["DEVIATION"] = abs(
            values - config["target_value"]
        )

    else:
        raise ValueError("Invalid selection rule")

    return df


# ============================================================
# 8. STANDARD PARAMETER PROCESSING FUNCTION
# ============================================================

def process_standard_parameter(df, config):

    df = convert_units(df, config)

    df = df.dropna(
        subset=["VALUE_STANDARD"]
    ).copy()

    df = calculate_deviation(df, config)

    # Count measurements per admission-day
    daily_counts = df.groupby(
        ["HADM_ID", "DAY_NO"]
    ).size()

    # Worst observation first.
    # For equal deviations, select the latest measurement.
    df = df.sort_values(
        ["HADM_ID", "DAY_NO", "DEVIATION", "CHARTTIME"],
        ascending=[True, True, False, False]
    )

    daily_df = df.drop_duplicates(
        subset=["HADM_ID", "DAY_NO"],
        keep="first"
    ).copy()

    return daily_df, df, daily_counts


# ============================================================
# 9. GCS-SPECIFIC PROCESSING FUNCTION
# ============================================================

def process_gcs_parameter(df, config):

    df = df.copy()

    df["VALUE_STANDARD"] = df["VALUENUM"]

    # Valid GCS component ranges
    valid_ranges = {
        "total": (3, 15),
        "eye": (1, 4),
        "verbal": (1, 5),
        "motor": (1, 6)
    }

    # Remove invalid component scores
    for component, (low, high) in valid_ranges.items():

        mask = df["COMPONENT"] == component

        df = df[
            (~mask) |
            (df["VALUE_STANDARD"].between(low, high))
        ].copy()

    # --------------------------------------------------------
    # A. Direct GCS Total
    # --------------------------------------------------------

    direct_total = df[
        df["COMPONENT"] == "total"
    ].copy()

    # Lowest GCS Total per admission-day.
    # If tied, select the latest observation.
    direct_total = direct_total.sort_values(
        ["HADM_ID", "DAY_NO", "VALUE_STANDARD", "CHARTTIME"],
        ascending=[True, True, True, False]
    )

    direct_daily = direct_total.drop_duplicates(
        subset=["HADM_ID", "DAY_NO"],
        keep="first"
    ).copy()

    # --------------------------------------------------------
    # B. Calculate GCS Total from components
    # --------------------------------------------------------

    components = df[
        df["COMPONENT"].isin(["eye", "verbal", "motor"])
    ].copy()

    # Select the lowest daily score for each component.
    # If tied, select the latest observation.
    components = components.sort_values(
        [
            "HADM_ID", "DAY_NO", "COMPONENT",
            "VALUE_STANDARD", "CHARTTIME"
        ],
        ascending=[True, True, True, True, False]
    )

    component_daily = components.drop_duplicates(
        subset=["HADM_ID", "DAY_NO", "COMPONENT"],
        keep="first"
    ).copy()

    # Pivot components into separate columns
    component_pivot = component_daily.pivot(
        index=["HADM_ID", "DAY_NO"],
        columns="COMPONENT",
        values="VALUE_STANDARD"
    ).reset_index()

    # Ensure all component columns exist
    required_components = ["eye", "verbal", "motor"]

    for component in required_components:

        if component not in component_pivot.columns:
            component_pivot[component] = np.nan

    # Require all three components
    component_pivot = component_pivot.dropna(
        subset=required_components
    ).copy()

    # Calculate total GCS
    component_pivot["VALUE_STANDARD"] = (
        component_pivot["eye"]
        + component_pivot["verbal"]
        + component_pivot["motor"]
    )

    # --------------------------------------------------------
    # C. Direct Total Has Priority
    # --------------------------------------------------------

    direct_keys = set(
        zip(
            direct_daily["HADM_ID"],
            direct_daily["DAY_NO"]
        )
    )

    # Calculate only when direct total is unavailable
    component_pivot = component_pivot[
        ~component_pivot.apply(
            lambda row: (
                row["HADM_ID"],
                row["DAY_NO"]
            ) in direct_keys,
            axis=1
        )
    ].copy()

    calculated_daily = component_pivot[
        ["HADM_ID", "DAY_NO", "VALUE_STANDARD"]
    ].copy()

    calculated_daily["COMPONENT"] = "calculated_total"

    # --------------------------------------------------------
    # D. Combine Direct and Calculated GCS
    # --------------------------------------------------------

    direct_result = direct_daily[
        ["HADM_ID", "DAY_NO", "VALUE_STANDARD"]
    ].copy()

    direct_result["COMPONENT"] = "direct_total"

    daily_df = pd.concat(
        [
            direct_result,
            calculated_daily
        ],
        ignore_index=True
    )

    # Raw valid observation counts per admission-day
    daily_counts = df.groupby(
        ["HADM_ID", "DAY_NO"]
    ).size()

    return daily_df, df, daily_counts


# ============================================================
# 10. LOAD EXTRACTED PARAMETER DATA
# ============================================================

df = pd.read_csv(
    chart_output_file,
    low_memory=False
)

df["HADM_ID"] = pd.to_numeric(
    df["HADM_ID"], errors="coerce"
)

df["CHARTTIME"] = pd.to_datetime(
    df["CHARTTIME"], errors="coerce"
)

df["VALUENUM"] = pd.to_numeric(
    df["VALUENUM"], errors="coerce"
)

df = df.dropna(
    subset=["HADM_ID", "CHARTTIME", "VALUENUM"]
).copy()

df["HADM_ID"] = df["HADM_ID"].astype("int64")

print("\n========== DAYWISE PROCESSING ==========")
print("Total extracted observations:", len(df))


# ============================================================
# 11. MERGE ADMISSION METADATA
# ============================================================

admission_info = admissions[
    ["HADM_ID", "ADMITTIME", "DISCHTIME", "TOTAL_DAYS"]
].copy()

df = df.merge(
    admission_info,
    on="HADM_ID",
    how="inner"
)

# Retain observations within admission period
df = df[
    (df["CHARTTIME"] >= df["ADMITTIME"]) &
    (df["CHARTTIME"] <= df["DISCHTIME"])
].copy()

print("Observations within admission period:", len(df))


# ============================================================
# 12. ASSIGN CALENDAR DAY
# ============================================================

# Day 1 = calendar date of admission
df["DAY_NO"] = (
    df["CHARTTIME"].dt.normalize()
    - df["ADMITTIME"].dt.normalize()
).dt.days + 1

# Keep valid calendar days
df = df[
    (df["DAY_NO"] >= 1) &
    (df["DAY_NO"] <= df["TOTAL_DAYS"])
].copy()


# ============================================================
# 13. PARAMETER-SPECIFIC PROCESSING
# ============================================================

processing_function = CONFIG.get(
    "processing_function",
    "standard"
)

if processing_function == "gcs":

    daily_df, df, daily_counts = process_gcs_parameter(
        df, CONFIG
    )

elif processing_function == "standard":

    daily_df, df, daily_counts = process_standard_parameter(
        df, CONFIG
    )

else:

    raise ValueError(
        f"Unknown processing function: {processing_function}"
    )


print("\n========== AGGREGATION COMPLETED ==========")
print("Processing function:", processing_function)
print("Valid observations:", len(df))
print("Selected daily observations:", len(daily_df))


# ============================================================
# 14. CREATE DAYWISE LOOKUP
# ============================================================

daily_lookup = daily_df.set_index(
    ["HADM_ID", "DAY_NO"]
)["VALUE_STANDARD"].to_dict()


# ============================================================
# 15. CREATE DAYWISE DATASET
# ============================================================

results = []

for row in admissions.itertuples(index=False):

    hadm_id = int(row.HADM_ID)
    total_days = int(row.TOTAL_DAYS)

    result = {
        "HADM_ID": hadm_id,
        "LOS": row.LOS
    }

    for day in range(1, max_days + 1):

        column = f"Day_{day}"

        if day > total_days:

            # Beyond discharge
            result[column] = ""

        else:

            # Missing measurement = $$
            result[column] = daily_lookup.get(
                (hadm_id, day),
                "$$"
            )

    results.append(result)


daywise_df = pd.DataFrame(results)


# ============================================================
# 16. SAVE DAYWISE DATA IN EXCEL FORMAT
# ============================================================

daywise_df.to_excel(
    daywise_output_file,
    index=False
)

print("\nDaywise dataset saved:", daywise_output_file)
print("Output shape:", daywise_df.shape)


# ============================================================
# 17. PROCESSING STATISTICS
# ============================================================

total_admissions = len(admissions)

admissions_with_measurements = (
    daily_df["HADM_ID"].nunique()
)

total_admission_days = int(
    admissions["TOTAL_DAYS"].sum()
)

measured_days = len(daily_df)

missing_days = total_admission_days - measured_days

multiple_days = (
    daily_counts > 1
).sum()

multiple_day_admissions = (
    daily_counts[daily_counts > 1]
    .reset_index()["HADM_ID"]
    .nunique()
)

extra_observations = (
    daily_counts[daily_counts > 1] - 1
).sum()


print("\n========== FINAL PROCESSING STATISTICS ==========")

print("Parameter:", parameter_name)

print("Total admissions:", total_admissions)

print(
    "Admissions with measurements:",
    admissions_with_measurements
)

print(
    "Admissions without measurements:",
    total_admissions - admissions_with_measurements
)

print("Total admission-days:", total_admission_days)

print("Admission-days with measurements:", measured_days)

print("Admission-days without measurements:", missing_days)

print("Days with multiple measurements:", multiple_days)

print(
    "Admissions with multiple-measurement days:",
    multiple_day_admissions
)

print("Total observations:", len(df))

print(
    "Extra observations beyond first per day:",
    extra_observations
)

print("Output shape:", daywise_df.shape)

print("Extracted CSV:", chart_output_file)

print("Daywise Excel:", daywise_output_file)

print("================================================")

