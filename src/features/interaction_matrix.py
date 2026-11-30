import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def load_id_mappings(processed_dir="data/processed"):
    """Load id_mappings.json and cast JSON string keys back to integers."""
    with open(Path(processed_dir) / "id_mappings.json", "r") as f:
        raw = json.load(f)

    return {
        "user_to_idx": {int(k): int(v) for k, v in raw["user_to_idx"].items()},
        "idx_to_user": {int(k): int(v) for k, v in raw["idx_to_user"].items()},
        "app_to_idx": {int(k): int(v) for k, v in raw["app_to_idx"].items()},
        "idx_to_app": {int(k): int(v) for k, v in raw["idx_to_app"].items()},
    }


def build_train_interaction_matrix(processed_dir="data/processed"):
    """Build sparse User x Game matrix R from train.parquet (Lecture 5.2)."""
    proc_path = Path(processed_dir)
    train = pd.read_parquet(proc_path / "train.parquet")
    mappings = load_id_mappings(proc_path)

    user_to_idx = mappings["user_to_idx"]
    app_to_idx = mappings["app_to_idx"]

    rows = train["user_id"].map(user_to_idx).to_numpy(dtype=np.int32)
    cols = train["app_id"].map(app_to_idx).to_numpy(dtype=np.int32)
    vals = train["affinity"].to_numpy(dtype=np.float32)

    n_users = len(user_to_idx)
    n_games = len(app_to_idx)

    R = csr_matrix((vals, (rows, cols)), shape=(n_users, n_games), dtype=np.float32)

    mem_mb = (R.data.nbytes + R.indices.nbytes + R.indptr.nbytes) / (1024 ** 2)
    sparsity = 100.0 * (1.0 - R.nnz / (n_users * n_games))
    print(f"Sparse Matrix Shape: {R.shape} | Non-zeros: {R.nnz:,}")
    print(f"Sparsity: {sparsity:.4f}% | Sparse RAM Footprint: {mem_mb:.2f} MB")

    return R, mappings


if __name__ == "__main__":
    build_train_interaction_matrix()