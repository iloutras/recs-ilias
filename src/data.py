from __future__ import annotations
import os
import pandas as pd
from typing import Tuple

ML100K_RATINGS = "data/ml-100k/u.data"
ML100K_ITEMS = "data/ml-100k/u.item"

def load_movielens_100k(ratings_path: str = ML100K_RATINGS,
                        items_path: str = ML100K_ITEMS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load ratings and item metadata.
    ratings: columns [user, item, rating, timestamp]
    items: columns [item, title, ...]
    """
    if not os.path.exists(ratings_path):
        raise FileNotFoundError(f"Missing ratings at {ratings_path}")
    if not os.path.exists(items_path):
        raise FileNotFoundError(f"Missing items at {items_path}")

    ratings = pd.read_csv(
        ratings_path, sep='\t', header=None,
        names=["user", "item", "rating", "timestamp"], engine="python"
    )

    items = pd.read_csv(
        items_path, sep='|', header=None, encoding='latin-1', engine="python"
    )
    items = items.rename(columns={0: "item", 1: "title"})
    items = items[["item", "title"]]
    return ratings, items

def leave_one_out_split(interactions: pd.DataFrame):
    """Leave-last-1 per user: last interaction by timestamp goes to test.
    Returns: (train_df[user,item], test_df[user,item])
    """
    if "timestamp" not in interactions.columns:
        raise ValueError("interactions must contain a 'timestamp' column for leave-one-out split.")
    inter_sorted = interactions.sort_values(["user", "timestamp"]).copy()
    last_idx = inter_sorted.groupby("user").tail(1).index
    test = inter_sorted.loc[last_idx, ["user", "item"]].reset_index(drop=True)
    train = inter_sorted.drop(index=last_idx)[["user", "item"]].reset_index(drop=True)
    return train, test

def make_train_test(ratings: pd.DataFrame, threshold: float = 4.0):
    """Return (train_df[user,item], test_df[user,item]) using rating>=threshold as 'like'."""
    interactions = ratings.copy()
    interactions = interactions.assign(liked=(interactions["rating"] >= threshold).astype(int))
    interactions = interactions[interactions["liked"] == 1][["user", "item", "timestamp"]]
    train, test = leave_one_out_split(interactions)
    return train, test
