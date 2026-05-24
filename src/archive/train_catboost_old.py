import polars as pl
from catboost import CatBoostRanker

print("LOAD DATA")

df = pl.read_parquet(
    "data/processed/train_features_v2.parquet"
)

# маленький subset
df = df.head(500_000)

print(df.shape)

# -------------------------
# fill nulls
# -------------------------

df = df.with_columns([
    pl.col("price").fill_null(0),
])

# -------------------------
# sort by query
# -------------------------

df = df.sort("query_id")

# -------------------------
# features
# -------------------------

features = [
    "char_ngram_sim",
    "word_overlap",
    "query_len",
    "title_len",
    "log_price",
    "click_conv_shifted",
    "query_in_title_ratio",
    "full_query_in_title",
    "overlap_norm",
]

print("BUILD MATRICES")

X = df.select(features).to_pandas()

y = df["item_contact"].to_numpy()

# -------------------------
# group sizes
# -------------------------

group_id = df["query_id"].to_numpy()

print("TRAIN CATBOOST")

model = CatBoostRanker(
    iterations=100,
    learning_rate=0.1,
    depth=6,
    loss_function="YetiRank",
    verbose=10,
)

model.fit(
    X,
    y,
    group_id=group_id,
)

print("DONE")