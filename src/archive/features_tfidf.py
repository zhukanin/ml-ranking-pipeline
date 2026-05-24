import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

print("TFIDF FULL START")

df = pl.read_parquet("data/raw/train-dset.parquet")

df_pd = df.select(["query_text", "item_title"]).to_pandas()

q = df_pd["query_text"].fillna("")
t = df_pd["item_title"].fillna("")

# 1. обучаем словарь
vectorizer = TfidfVectorizer(max_features=5000)
vectorizer.fit(q + t)

# 2. векторизация
q_vec = vectorizer.transform(q)
t_vec = vectorizer.transform(t)

# 3. построчная similarity (ВАЖНО: без матриц!)
sim = (q_vec.multiply(t_vec)).sum(axis=1).A1

# добавляем обратно в polars
df = df.with_columns(
    pl.Series("tfidf_sim", sim)
)

print(df.select(["tfidf_sim"]).describe())

df.write_parquet("data/processed/train_with_tfidf.parquet")

print("DONE")