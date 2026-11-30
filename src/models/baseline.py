from pathlib import Path

import numpy as np
import pandas as pd


def build_popularity_baseline(processed_dir="data/processed"):
    """Rank games by the positive review rate and log-scaled review count."""
    path = Path(processed_dir)
    train = pd.read_parquet(
        path / "train.parquet", columns=["app_id", "is_recommended", "hours"]
    )
    scores = train.groupby("app_id", as_index=False).agg(
        train_reviews=("is_recommended", "size"),
        pos_rate=("is_recommended", "mean"),
        median_hours=("hours", "median"),
    )
    scores["baseline_score"] = scores["pos_rate"] * np.log1p(scores["train_reviews"])
    scores.to_parquet(path / "baseline_scores.parquet", index=False)
    return scores


if __name__ == "__main__":
    scores = build_popularity_baseline()
    print(scores.nlargest(10, "baseline_score").to_string(index=False))
