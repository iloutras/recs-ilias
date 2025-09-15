# Recs Ilias – Beginner Recommender Project

A clean, beginner‑friendly recommender system project using MovieLens 100k.

## What’s inside
- Popularity baseline (non‑ML)
- SVD collaborative filtering (via `scikit-surprise`)
- Metrics: Precision@K, Recall@K, NDCG@K
- `demo()` to print top‑N recs

## Quickstart
```bash
# 1) Create & activate venv
python3 -m venv .venv
source .venv/bin/activate

# 2) Install deps
bash scripts/setup.sh

# 3) Put MovieLens 100k files here:
# recs-ilias/data/ml-100k/u.data
# recs-ilias/data/ml-100k/u.item

# 4) Run demo
PYTHONPATH=. python -c "from src.recommend import demo; demo(user_id=1, N=10, model='svd')"
# or popularity
PYTHONPATH=. python -c "from src.recommend import demo; demo(user_id=1, N=10, model='popularity')"
```

## Notes
- If `scikit-surprise` fails to install on your Mac, use the `popularity` model first
  and we can add an alternative CF later.
