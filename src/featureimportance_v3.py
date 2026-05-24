import pandas as pd
import polars as pl
from catboost import CatBoostRanker, Pool

# =========================================================
# SETTINGS
# =========================================================

MODEL_PATH = "catboost_ranker.cbm"

# =========================================================
# LOAD MODEL
# =========================================================

print("LOAD MODEL")

cb_model = CatBoostRanker()
cb_model.load_model(MODEL_PATH)

print("MODEL LOADED")
print("best iteration:", cb_model.get_best_iteration())

# берём список фич прямо из модели
features = cb_model.feature_names_

print("\nMODEL FEATURES:")
print(features)

# =========================================================
# LOAD TRAIN DATA
# =========================================================

print("\nLOAD TRAIN DATA")

train_df = pl.read_parquet(
    "data/processed/train_split.parquet"
)

# важно для ranking
train_df = train_df.sort("query_id")

X_train = train_df.select(features).to_pandas()
y_train = train_df["item_contact"].to_numpy()

train_pool = Pool(
    data=X_train,
    label=y_train,
    group_id=train_df["query_id"].to_numpy()
)

print("TRAIN POOL READY")

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

print("\n=== PredictionValuesChange ===")

fi_pred = cb_model.get_feature_importance(
    train_pool,
    type="PredictionValuesChange"
)

pred_df = pd.DataFrame({
    "feature": features,
    "importance": fi_pred
})

pred_df = pred_df.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

print(pred_df.round(4))

# =========================================================
# LOSS FUNCTION CHANGE
# =========================================================

print("\n=== LossFunctionChange ===")

fi_loss = cb_model.get_feature_importance(
    train_pool,
    type="LossFunctionChange"
)

loss_df = pd.DataFrame({
    "feature": features,
    "importance_loss": fi_loss
})

loss_df = loss_df.sort_values(
    by="importance_loss",
    ascending=False
).reset_index(drop=True)

print(loss_df.round(4))

# =========================================================
# SAVE
# =========================================================

pred_df.to_csv(
    "catboost_feature_importance.csv",
    index=False
)

loss_df.to_csv(
    "catboost_loss_function_change.csv",
    index=False
)

print("\nDONE")
print("saved:")
print("- catboost_feature_importance.csv")
print("- catboost_loss_function_change.csv")