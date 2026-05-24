import polars as pl

print("LOAD DATA")

df = pl.read_parquet(
    "data/raw/train-dset.parquet"
)

# =========================================================
# BASIC INFO
# =========================================================

print("\n=== DATASET SHAPE ===")
print(df.shape)

print("\n=== COLUMNS ===")
print(df.columns)

print("\n=== SAMPLE ===")
print(df.head())

# =========================================================
# NULL VALUES
# =========================================================

print("\n=== NULL COUNTS ===")

nulls = (
    df.null_count()
    .transpose(include_header=True)
    .rename({
        "column": "feature",
        "column_0": "null_count"
    })
    .sort("null_count", descending=True)
)

print(nulls)

# =========================================================
# TARGET DISTRIBUTION
# =========================================================

print("\n=== TARGET DISTRIBUTION ===")

target_dist = (
    df["item_contact"]
    .value_counts()
    .sort("item_contact")
)

print(target_dist)

positive_rate = (
    df["item_contact"]
    .mean()
)

print(f"\nPositive rate: {positive_rate:.4f}")

# =========================================================
# QUERY GROUP STATS
# =========================================================

print("\n=== QUERY GROUP SIZE ===")

query_sizes = (
    df.group_by("query_id")
    .len()
)

print(query_sizes.describe())

print("\nTop largest queries:")
print(
    query_sizes
    .sort("len", descending=True)
    .head(10)
)

# =========================================================
# CATEGORY COVERAGE
# =========================================================

print("\n=== UNIQUE COUNTS ===")

cols = [
    "query_id",
    "item_id",
    "query_cat",
    "query_mcat",
    "query_loc",
]

for col in cols:
    print(f"{col}: {df[col].n_unique()}")