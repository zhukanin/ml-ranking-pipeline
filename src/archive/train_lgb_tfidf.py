import polars as pl
import lightgbm as lgb

print("LOAD DATA")

df = pl.read_parquet("data/processed/train_with_tfidf.parquet")

df = df.drop_nulls("item_contact")

print("BUILD FEATURES")

features = ["tfidf_sim", "price"]

df = df.with_columns(
    pl.col("price").fill_null(0)
)

# ❗ ВАЖНО: сначала фиксируем порядок
df = df.sort("query_id")

# X и y уже в этом порядке
X = df.select(features).to_pandas()
y = df["item_contact"].to_numpy()

# group считается строго по этому же порядку
group = df.group_by("query_id", maintain_order=True).len()["len"].to_list()

print("TRAIN MODEL")

model = lgb.LGBMRanker(
    objective="lambdarank",
    metric="ndcg",
    n_estimators=200,
    learning_rate=0.1,
)

model.fit(X, y, group=group)
model.booster_.save_model("data/processed/lgb_ranker.txt")
print("DONE")