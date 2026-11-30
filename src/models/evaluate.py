import argparse

import numpy as np
import pandas as pd

from src.models.hybrid import HybridRecommender


def ranking_metrics(recommended, relevant, top_k):
    """Return Precision@K, Recall@K, and NDCG@K for one user."""
    hits = [app_id in relevant for app_id in recommended[:top_k]]
    discounts = 1 / np.log2(np.arange(2, len(hits) + 2))
    ideal = 1 / np.log2(np.arange(2, min(len(relevant), top_k) + 2))
    return sum(hits) / top_k, sum(hits) / len(relevant), np.dot(hits, discounts) / ideal.sum()


def evaluate_models(top_k=10, max_users=100, processed_dir="data/processed"):
    if top_k < 1 or max_users < 1:
        raise ValueError("Use a positive top-k and number of users.")

    model = HybridRecommender(processed_dir)
    test = pd.read_parquet(model.path / "test.parquet",
                           columns=["user_id", "app_id", "is_recommended"])
    positives = test[
        test["is_recommended"]
        & test["user_id"].isin(model.user_to_idx)
        & test["app_id"].isin(model.app_to_idx)
    ]
    if positives.empty:
        raise ValueError("No positive test reviews have both a known user and a known game.")

    users = positives["user_id"].drop_duplicates().sample(
        n=min(max_users, positives["user_id"].nunique()), random_state=42
    ).tolist()
    relevant_games = positives[positives["user_id"].isin(users)].groupby("user_id")["app_id"].agg(set)
    train = pd.read_parquet(
        model.path / "train.parquet",
        columns=["user_id", "app_id", "is_recommended"],
        filters=[("user_id", "in", users)],
    )
    histories = train.groupby("user_id")
    methods = ("baseline", "content", "svd", "hybrid")
    metrics = {method: [] for method in methods}

    for user_id, relevant in relevant_games.items():
        history = histories.get_group(user_id)
        relevant = relevant.difference(history["app_id"])
        if not relevant:
            continue
        for method in methods:
            results = model.recommend(user_id, top_k, method=method, history=history)
            metrics[method].append(ranking_metrics(results["app_id"].tolist(), relevant, top_k))

    if not metrics["baseline"]:
        raise ValueError("No sampled users had unseen, relevant games in the test split.")

    report = pd.DataFrame(
        [np.mean(metrics[method], axis=0) for method in methods],
        index=methods,
        columns=[f"Precision@{top_k}", f"Recall@{top_k}", f"NDCG@{top_k}"],
    )
    report.index.name = "Model"
    report["Users"] = len(metrics["baseline"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare recommenders on positive test reviews.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-users", type=int, default=100)
    args = parser.parse_args()
    print(evaluate_models(args.top_k, args.max_users).round(5).to_string())
