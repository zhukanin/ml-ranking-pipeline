import polars as pl
import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMRanker
from catboost import CatBoostRanker, Pool

print("LOAD DATA")
train_df = pl.read_parquet("data/processed/train_split.parquet")
valid_df = pl.read_parquet("data/processed/valid_split.parquet")

# -------------------------
# FEATURES
# -------------------------
features = [
    "word_overlap",
    "char_ngram_sim",
    "query_len",
    "title_len",
    "log_price",
    "click_conv_shifted",
    "query_in_title_ratio",
    "full_query_in_title",
    "overlap_norm",
    "mcat_match",
    "loc_match"
]

# -------------------------
# PREPROCESSING
# -------------------------
# FIX: fill_null applied correctly (was lost in a loop before)
train_df = train_df.with_columns(pl.col("price").fill_null(0))
valid_df = valid_df.with_columns(pl.col("price").fill_null(0))

train_df = train_df.sort("query_id")
valid_df = valid_df.sort("query_id")

# -------------------------
# SPLIT X/y
# -------------------------
X_train = train_df.select(features).to_pandas()
y_train = train_df["item_contact"].to_numpy()
X_valid = valid_df.select(features).to_pandas()
y_valid = valid_df["item_contact"].to_numpy()

# FIX: explicit sort by query_id before extracting group sizes
train_group = (
    train_df.group_by("query_id", maintain_order=True)
    .len()["len"]
    .to_list()
)

valid_group = (
    valid_df.group_by("query_id", maintain_order=True)
    .len()["len"]
    .to_list()
)

print("train groups:", len(train_group))
print("valid groups:", len(valid_group))

print("train rows:", len(train_df))
print("valid rows:", len(valid_df))

print("train sum groups:", sum(train_group))
print("valid sum groups:", sum(valid_group))

# =========================================================
# 🟦 LIGHTGBM
# =========================================================
print("\nTRAIN LIGHTGBM")
lgb_model = LGBMRanker(
    objective="lambdarank",
    n_estimators=500,
    learning_rate=0.1,
)
lgb_model.fit(
    X_train, y_train,
    group=train_group,
    eval_set=[(X_valid, y_valid)],
    eval_group=[valid_group],
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(50),
    ],
)
lgb_preds = lgb_model.predict(X_valid)
valid_df = valid_df.with_columns(pl.Series("lgb_pred", lgb_preds))

# =========================================================
# 🟧 CATBOOST
# =========================================================
print("\nTRAIN CATBOOST")

train_pool = Pool(
    data=X_train,
    label=y_train,
    group_id=train_df["query_id"].to_numpy()
)

valid_pool = Pool(
    data=X_valid,
    label=y_valid,
    group_id=valid_df["query_id"].to_numpy()
)

cb_model = CatBoostRanker(
    iterations=500,
    depth=6,
    learning_rate=0.1,
    loss_function="YetiRank",
    verbose=50,
    early_stopping_rounds=50,
)

cb_model.fit(
    train_pool,
    eval_set=valid_pool,
    use_best_model=True
)
cb_preds = cb_model.predict(X_valid)
valid_df = valid_df.with_columns(pl.Series("cb_pred", cb_preds))

# =========================================================
# 📊 NDCG (custom exponential decay weights)
# =========================================================
def dcg(relevances, k=10):
    relevances = np.asarray(relevances)[:k]
    weights = 0.97 ** np.arange(len(relevances))
    return np.sum(relevances * weights)

def ndcg(relevances, k=10):
    ideal = sorted(relevances, reverse=True)
    ideal_dcg = dcg(ideal, k)
    if ideal_dcg == 0:
        return 0
    return dcg(relevances, k) / ideal_dcg

def evaluate(pred_col):
    scores = []
    for _, group in valid_df.group_by("query_id"):
        group = group.sort(pred_col, descending=True)
        rel = group["item_contact"].to_list()
        scores.append(ndcg(rel, k=10))
    return np.mean(scores)

# =========================================================
# RESULTS
# =========================================================
lgb_score = evaluate("lgb_pred")
cb_score = evaluate("cb_pred")

print("\n==================== RESULTS ====================")
print(f"LightGBM NDCG@10 : {lgb_score:.4f}")
print(f"CatBoost NDCG@10 : {cb_score:.4f}")
print(f"Delta             : {cb_score - lgb_score:+.4f}")
print("=================================================\n")

# ======================== СОХРАНЕНИЕ МОДЕЛИ ========================
cb_model.save_model("catboost_ranker.cbm")
print("✅ Модель сохранена как catboost_ranker.cbm")

# ======================== FEATURE IMPORTANCE ========================
print("\n=== FEATURE IMPORTANCE (CatBoost) ===")

# Самый удобный вариант
fi = cb_model.get_feature_importance(prettified=True)
print(fi)

# Или в виде красивой таблицы
fi_df = pd.DataFrame({
    'feature': features,                    # используем твой список
    'importance': cb_model.get_feature_importance()
}).sort_values(by='importance', ascending=False)

print("\nОтсортировано по важности:")
print(fi_df)

# Сохраняем в файл
fi_df.to_csv("catboost_feature_importance.csv", index=False)
print("📁 Feature importance сохранён в catboost_feature_importance.csv")