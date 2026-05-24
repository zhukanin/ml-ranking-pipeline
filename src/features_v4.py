import polars as pl

print("LOAD DATA")

df = pl.read_parquet("data/raw/train-dset.parquet")

# =========================================================
# CLEANING
# =========================================================
df = df.with_columns([
    pl.col("query_text").fill_null("").str.to_lowercase(),
    pl.col("item_title").fill_null("").str.to_lowercase(),
    pl.col("price").fill_null(0),
    pl.col("item_query_click_conv").fill_null(-1),
])

print("BUILD BASIC FEATURES")

# =========================================================
# WORD OVERLAP
# =========================================================
df = df.with_columns(
    (
        pl.col("query_text")
        .str.split(" ")
        .list.set_intersection(
            pl.col("item_title").str.split(" ")
        )
        .list.len()
    ).alias("word_overlap")
)

# =========================================================
# LENGTH FEATURES
# =========================================================
df = df.with_columns([
    pl.col("query_text").str.len_chars().alias("query_len"),
    pl.col("item_title").str.len_chars().alias("title_len"),
])

# =========================================================
# PRICE FEATURES
# =========================================================
df = df.with_columns(
    (pl.col("price") + 1).log().alias("log_price")
)

# =========================================================
# CLICK FEATURE
# =========================================================
df = df.with_columns(
    (pl.col("item_query_click_conv") + 1).alias("click_conv_shifted")
)

# =========================================================
# NORMALIZED FEATURES
# =========================================================
df = df.with_columns([
    (
        pl.col("word_overlap") / (pl.col("query_len") + 1)
    ).alias("query_in_title_ratio"),

    (
        pl.col("word_overlap") / (pl.col("query_len") + 1)
    ).alias("overlap_norm"),
])

# =========================================================
# FULL MATCH FEATURE
# =========================================================
df = df.with_columns(
    pl.struct(["query_text", "item_title"]).map_elements(
        lambda x: int(x["query_text"] in x["item_title"]),
        return_dtype=pl.Int8
    ).alias("full_query_in_title")
)

# =========================================================
# CATEGORICAL MATCH FEATURES
# =========================================================
df = df.with_columns([
    (pl.col("query_loc") == pl.col("item_loc"))
    .cast(pl.Int8)
    .alias("loc_match"),

    (pl.col("query_mcat") == pl.col("item_mcat_id"))
    .cast(pl.Int8)
    .alias("mcat_match"),
])

# =========================================================
# FAST CHAR NGRAM SIMILARITY (NO SKLEARN)
# =========================================================

def char_ngrams(text: str, n=3):
    if not text:
        return set()
    text = text[:200]  # защита от слишком длинных строк
    return {text[i:i+n] for i in range(len(text) - n + 1)}

def char_ngram_similarity(q, t, n=3):
    q_set = char_ngrams(q, n)
    t_set = char_ngrams(t, n)

    if not q_set or not t_set:
        return 0.0

    inter = len(q_set & t_set)
    union = len(q_set | t_set)

    return inter / union


print("CHAR NGRAM SIM (FAST)")

queries = df["query_text"].to_list()
titles = df["item_title"].to_list()

batch_size = 200_000
char_sim = []

for i in range(0, len(queries), batch_size):
    q_batch = queries[i:i+batch_size]
    t_batch = titles[i:i+batch_size]

    batch_sim = [
        char_ngram_similarity(q, t, n=3)
        for q, t in zip(q_batch, t_batch)
    ]

    char_sim.extend(batch_sim)

df = df.with_columns(
    pl.Series("char_ngram_sim", char_sim)
)

# =========================================================
# SAVE
# =========================================================
print("SAVE")

df.write_parquet(
    "data/processed/train_features_v4.parquet"
)

print("DONE")