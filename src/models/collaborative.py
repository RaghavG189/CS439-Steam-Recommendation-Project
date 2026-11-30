from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from src.features.interaction_matrix import build_train_interaction_matrix, load_id_mappings


def score_item_factors(user_factors, item_factors):
    """Compute each game's dot product with one user's latent factors."""
    return np.sum(item_factors * user_factors, axis=1)


def _prepare_validation_data(processed_dir, user_to_idx, app_to_idx, max_eval_users=2000):
    """Collect seen training games and positive ground-truth validation games per user."""
    proc_path = Path(processed_dir)
    train = pd.read_parquet(proc_path / "train.parquet", columns=["user_id", "app_id"])
    val = pd.read_parquet(
        proc_path / "val.parquet", columns=["user_id", "app_id", "is_recommended"]
    )

    # Filter validation to positive recommendations for users/games known in Train
    val_pos = val[
        val["is_recommended"]
        & val["user_id"].isin(user_to_idx)
        & val["app_id"].isin(app_to_idx)
    ].copy()
    val_pos["u_idx"] = val_pos["user_id"].map(user_to_idx)
    val_pos["a_idx"] = val_pos["app_id"].map(app_to_idx)

    val_ground_truth = (
        val_pos.groupby("u_idx")["a_idx"].apply(set).to_dict()
    )

    # Sample up to max_eval_users for fast hyperparameter tuning
    eval_users = np.array(sorted(val_ground_truth.keys()), dtype=np.int32)
    if len(eval_users) > max_eval_users:
        rng = np.random.default_rng(42)
        eval_users = rng.choice(eval_users, size=max_eval_users, replace=False)

    eval_user_set = set(eval_users.tolist())
    train_sub = train[train["user_id"].map(user_to_idx).isin(eval_user_set)].copy()
    train_sub["u_idx"] = train_sub["user_id"].map(user_to_idx)
    train_sub["a_idx"] = train_sub["app_id"].map(app_to_idx)

    train_seen = (
        train_sub.groupby("u_idx")["a_idx"].apply(lambda s: s.to_numpy(dtype=np.int32)).to_dict()
    )

    return eval_users, val_ground_truth, train_seen


def _evaluate_svd_topk(user_factors, item_factors, eval_users, val_ground_truth, train_seen, k_top=10):
    """Compute Mean Precision@K and Recall@K on the validation holdout set (Lecture 10.2)."""
    precisions = []
    recalls = []

    for u_idx in eval_users:
        relevant = val_ground_truth[int(u_idx)]
        if not relevant:
            continue

        # Matrix-vector dot product: user latent vector @ item latent matrix^T (Lecture 5.2)
        scores = score_item_factors(user_factors[u_idx], item_factors)

        # Mask out games already played in Train so we only score new games
        seen = train_seen.get(int(u_idx))
        if seen is not None:
            scores[seen] = -np.inf

        top_indices = np.argpartition(scores, -k_top)[-k_top:]
        hits = sum(1 for idx in top_indices if int(idx) in relevant)

        precisions.append(hits / k_top)
        recalls.append(hits / len(relevant))

    return float(np.mean(precisions)), float(np.mean(recalls))


def train_and_tune_svd(processed_dir="data/processed", candidate_ranks=(20, 50, 100), k_top=10):
    """Fit TruncatedSVD, tune latent rank k on validation set, and save latent factors."""
    proc_path = Path(processed_dir)
    R_train, mappings = build_train_interaction_matrix(proc_path)

    eval_users, val_ground_truth, train_seen = _prepare_validation_data(
        proc_path, mappings["user_to_idx"], mappings["app_to_idx"]
    )
    print(f"Tuning SVD rank k on {len(eval_users):,} validation users (Top-{k_top})...")

    best_k = None
    best_recall = -1.0
    best_factors = None
    tuning_results = []

    for rank in candidate_ranks:
        svd = TruncatedSVD(n_components=rank, random_state=42)
        user_factors = svd.fit_transform(R_train).astype(np.float32)      # U * Sigma: (N_users, k)
        item_factors = svd.components_.T.astype(np.float32)               # V:         (M_games, k)

        prec, rec = _evaluate_svd_topk(
            user_factors, item_factors, eval_users, val_ground_truth, train_seen, k_top=k_top
        )
        explained_var = float(svd.explained_variance_ratio_.sum())
        tuning_results.append((rank, explained_var, prec, rec))
        print(
            f"  k={rank:<3} | Explained Var: {explained_var:.4f} | "
            f"Val Precision@{k_top}: {prec:.5f} | Val Recall@{k_top}: {rec:.5f}"
        )

        if rec > best_recall:
            best_recall = rec
            best_k = rank
            best_factors = (user_factors, item_factors)

    out_file = proc_path / "svd_factors.npz"
    np.savez_compressed(
        out_file,
        user_factors=best_factors[0],
        item_factors=best_factors[1],
        best_k=np.array([best_k], dtype=np.int32),
    )
    print(f"\nSelected best_k={best_k} (Val Recall@{k_top}={best_recall:.5f}). Saved to {out_file}")
    return tuning_results


def predict_svd_scores(user_id, processed_dir="data/processed"):
    """
    Helper for Ethan's hybrid ranker:
    Returns a DataFrame of ['app_id', 'svd_score'] normalized to [0, 1] for a known user_id,
    or None if user_id is a cold-start user not present in Train.
    """
    proc_path = Path(processed_dir)
    mappings = load_id_mappings(proc_path)
    user_to_idx = mappings["user_to_idx"]

    if int(user_id) not in user_to_idx:
        return None

    data = np.load(proc_path / "svd_factors.npz")
    user_factors = data["user_factors"]
    item_factors = data["item_factors"]

    u_idx = user_to_idx[int(user_id)]
    raw_scores = score_item_factors(user_factors[u_idx], item_factors)

    # Min-Max scale to [0, 1] for hybrid blending with TF-IDF cosine similarity (Lecture 9.2)
    s_min, s_max = raw_scores.min(), raw_scores.max()
    norm_scores = (raw_scores - s_min) / (s_max - s_min + 1e-8)

    idx_to_app = mappings["idx_to_app"]
    app_ids = [idx_to_app[i] for i in range(len(norm_scores))]
    return pd.DataFrame({"app_id": app_ids, "svd_score": norm_scores.astype(np.float32)})


if __name__ == "__main__":
    train_and_tune_svd()
