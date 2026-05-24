import polars as pl
import numpy as np

print("LOAD DATA")

df = pl.read_parquet(
    "data/processed/train_features_v4.parquet"
)

print(df.shape)

# -----------------------------------
# UNIQUE QUERY IDS
# -----------------------------------
query_ids = (
    df["query_id"]
    .unique()
    .to_numpy()
)

print("queries:", len(query_ids))

# reproducibility
np.random.seed(42)

np.random.shuffle(query_ids)

# -----------------------------------
# 80/20 split
# -----------------------------------
split_idx = int(len(query_ids) * 0.8)

train_queries = set(query_ids[:split_idx])
valid_queries = set(query_ids[split_idx:])

# -----------------------------------
# FILTER
# -----------------------------------
train_df = df.filter(
    pl.col("query_id").is_in(train_queries)
)

valid_df = df.filter(
    pl.col("query_id").is_in(valid_queries)
)

print("train:", train_df.shape)
print("valid:", valid_df.shape)

# -----------------------------------
# SAVE
# -----------------------------------
train_df.write_parquet(
    "data/processed/train_split.parquet"
)

valid_df.write_parquet(
    "data/processed/valid_split.parquet"
)

print("DONE")