from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.preprocessing import minmax_scale, normalize

from src.features.interaction_matrix import load_id_mappings
from src.models.collaborative import score_item_factors


PLATFORMS = ("win", "mac", "linux", "steam_deck")


class HybridRecommender:
    def __init__(self, processed_dir="data/processed"):
        self.path = Path(processed_dir)
        self.games = pd.read_parquet(self.path / "games_aligned.parquet")
        self.features = normalize(load_npz(self.path / "game_content_features.npz"))
        mappings = load_id_mappings(self.path)
        self.user_to_idx = mappings["user_to_idx"]
        self.app_to_idx = mappings["app_to_idx"]

        with np.load(self.path / "svd_factors.npz") as factors:
            self.user_factors = factors["user_factors"]
            self.item_factors = factors["item_factors"]

        mapped_rows = self.games["app_id"].map(self.app_to_idx)
        if (
            len(self.games) != self.features.shape[0]
            or len(self.games) != len(self.item_factors)
            or len(self.games) != len(self.app_to_idx)
            or not np.array_equal(mapped_rows.to_numpy(), np.arange(len(self.games)))
        ):
            raise ValueError("Rerun the metadata encoder with the current ID mappings.")

        baseline = pd.read_parquet(self.path / "baseline_scores.parquet")
        scores = self.games["app_id"].map(baseline.set_index("app_id")["baseline_score"])
        self.popularity = minmax_scale(scores.fillna(0).to_numpy())

    def recommend(self, user_id=None, top_k=10, max_price=None, platform=None,
                  content_weight=0.5, method="hybrid", history=None):
        if top_k < 1 or not 0 <= content_weight <= 1:
            raise ValueError("Use a positive top-k and a content weight between 0 and 1.")
        if platform is not None and platform not in PLATFORMS:
            raise ValueError(f"Choose one of these platforms: {', '.join(PLATFORMS)}.")
        if max_price is not None and (not np.isfinite(max_price) or max_price < 0):
            raise ValueError("Use a nonnegative, finite budget.")
        if method not in ("baseline", "content", "svd", "hybrid"):
            raise ValueError(f"Unknown ranking method: {method}")

        if history is None:
            history = (
                pd.read_parquet(self.path / "train.parquet",
                                columns=["app_id", "is_recommended"],
                                filters=[("user_id", "==", user_id)])
                if user_id in self.user_to_idx
                else pd.DataFrame(columns=["app_id", "is_recommended"])
            )

        content_scores = None
        svd_scores = None
        if method in ("content", "hybrid"):
            liked = history.loc[history["is_recommended"].eq(True), "app_id"]
            liked_rows = liked.map(self.app_to_idx).dropna().to_numpy(dtype=int)
            if len(liked_rows):
                # Average the feature rows for games the user liked.
                profile = np.asarray(self.features[liked_rows].mean(axis=0))
                content_scores = minmax_scale((self.features @ normalize(profile).ravel()))

        if method in ("svd", "hybrid") and user_id in self.user_to_idx:
            user_row = self.user_to_idx[user_id]
            svd_scores = minmax_scale(score_item_factors(
                self.user_factors[user_row], self.item_factors
            ))

        scores = self.popularity
        if content_scores is not None and svd_scores is not None:
            scores = content_weight * content_scores + (1 - content_weight) * svd_scores
        elif content_scores is not None:
            scores = content_scores
        elif svd_scores is not None:
            scores = svd_scores

        # Skip every game the user has already reviewed, including dislikes.
        eligible = ~self.games["app_id"].isin(history["app_id"])
        if max_price is not None:
            eligible &= self.games["price_final"].le(max_price)
        if platform is not None:
            eligible &= self.games[platform].fillna(False)

        results = self.games[["app_id", "title", "price_final"]].copy()
        results["score"] = scores
        return results[eligible].nlargest(top_k, "score").reset_index(drop=True)
