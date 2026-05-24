# ML Ranking Pipeline (Learning to Rank)

This project implements a Learning-to-Rank system for search/product ranking using engineered features and gradient boosting models (CatBoost / LightGBM).

---

## 🚀 Project Goal

The goal is to rank items for a given query using handcrafted features and ranking models optimized for NDCG.

---

## 📊 Pipeline Overview

1. Raw data loading (`data/raw/train-dset.parquet`)
2. Feature engineering (`src/features_v4.py`)
3. Dataset split by `query_id` (`src/split_v3.py`)
4. Model training & comparison (`src/evaluate_compare.py`)
5. Feature importance analysis (`src/featureimportance_v3.py`)

---

## 🧠 Features

- word_overlap
- char_ngram_sim
- query_len
- title_len
- log_price
- click_conv_shifted
- query_in_title_ratio
- full_query_in_title
- overlap_norm
- loc_match
- mcat_match

---

## 📈 Models

### CatBoostRanker
- loss function: `YetiRank`

### LightGBM Ranker
- objective: `LambdaRank`

---

## 📏 Evaluation Metric

Custom `NDCG@10` with exponential discount weighting.

Evaluation is performed at query level.

---

## 📁 Project Structure

```text
src/
├── eda.py
├── evaluate_compare.py
├── featureimportance_v3.py
├── features_v4.py
└── split_v3.py

▶️ How to Run
python src/features_v4.py
python src/split_v3.py
python src/evaluate_compare.py
python src/featureimportance_v3.py

📌 Notes
Large datasets are excluded via .gitignore
Models and intermediate artifacts are not stored in Git
Repository contains reproducible ML pipeline code

## Dataset
Raw dataset is not included in the repository due to file size limitations.

Download dataset here:
- Google Drive: https://drive.google.com/file/d/1TnEFO1HvTOayaqFOLu7zJqqRsl2Kde5X/view?usp=sharing

Place file here:
data/raw/train-dset.parquet