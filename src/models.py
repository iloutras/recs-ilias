from __future__ import annotations
import pandas as pd
from surprise import Dataset, Reader, SVD
from typing import List, Dict, Set

class PopularityRecommender:
    def __init__(self):
        self.ranked_items: List[int] = []
        self.user_hist: Dict[int, Set[int]] = {}

    def fit(self, df_train: pd.DataFrame):
        # df_train: columns [user, item]
        self.user_hist = df_train.groupby('user')['item'].apply(set).to_dict()
        counts = df_train.groupby('item').size().sort_values(ascending=False)
        self.ranked_items = counts.index.tolist()
        return self

    def recommend(self, user: int, N: int = 10) -> List[int]:
        seen = self.user_hist.get(user, set())
        recs = [i for i in self.ranked_items if i not in seen]
        return recs[:N]

class SVDBased:
    def __init__(self, n_factors: int = 50, random_state: int = 42):
        self.model = SVD(n_factors=n_factors, random_state=random_state)
        self.all_items: List[int] = []
        self.train_user_items: Dict[int, Set[int]] = {}

    def fit(self, ratings_df: pd.DataFrame):
        """ratings_df: columns [user, item, rating] (explicit ratings)."""
        reader = Reader(rating_scale=(ratings_df.rating.min(), ratings_df.rating.max()))
        data = Dataset.load_from_df(ratings_df[["user", "item", "rating"]], reader)
        trainset = data.build_full_trainset()
        self.model.fit(trainset)
        self.all_items = list(ratings_df["item"].unique())
        self.train_user_items = ratings_df.groupby('user')['item'].apply(set).to_dict()
        return self

    def recommend(self, user: int, N: int = 10) -> List[int]:
        seen = self.train_user_items.get(user, set())
        candidates = [i for i in self.all_items if i not in seen]
        scored = [(i, self.model.predict(user, i).est) for i in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [i for i, _ in scored[:N]]
