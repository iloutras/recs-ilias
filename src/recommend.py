from __future__ import annotations
from typing import List
from .data import load_movielens_100k, make_train_test
from .models import PopularityRecommender, SVDBased

def recommend_topN(user_id: int, N: int = 10, model: str = "popularity") -> List[int]:
    ratings, items = load_movielens_100k()

    # Train/test split for popularity (implicit)
    train_imp, _ = make_train_test(ratings, threshold=4.0)

    if model == "popularity":
        pop = PopularityRecommender().fit(train_imp)
        return pop.recommend(user_id, N)

    elif model == "svd":
        # For SVD we use the explicit ratings to fit
        svd = SVDBased().fit(ratings)
        return svd.recommend(user_id, N)

    else:
        raise ValueError("Unknown model. Use 'popularity' or 'svd'.")

def demo(user_id: int = 1, N: int = 10, model: str = "popularity"):
    ratings, items = load_movielens_100k()
    recs = recommend_topN(user_id=user_id, N=N, model=model)
    titles = items[items["item"].isin(recs)].set_index("item").loc[recs]["title"].tolist()
    print(f"Model: {model} | User: {user_id} | Top-{N} recommendations:")
    for rank, (iid, title) in enumerate(zip(recs, titles), start=1):
        print(f"{rank:2d}. [{iid}] {title}")
