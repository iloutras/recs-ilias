import numpy as np
from typing import List, Iterable

def precision_at_k(recommended: List[int], ground_truth: Iterable[int], k: int = 10) -> float:
    rec_k = recommended[:k]
    hits = len(set(rec_k) & set(ground_truth))
    return hits / k if k else 0.0

def recall_at_k(recommended: List[int], ground_truth: Iterable[int], k: int = 10) -> float:
    gt = set(ground_truth)
    if not gt:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k) & gt)
    return hits / len(gt)

def ndcg_at_k(recommended: List[int], ground_truth: Iterable[int], k: int = 10) -> float:
    gt = set(ground_truth)
    rec_k = recommended[:k]
    dcg = 0.0
    for i, item in enumerate(rec_k, start=1):
        if item in gt:
            dcg += 1.0 / np.log2(i + 1)
    ideal_hits = min(len(gt), k)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0
