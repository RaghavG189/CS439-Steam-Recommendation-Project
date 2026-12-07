import argparse
from pathlib import Path

import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


def recommend_similar_games(title=None, top_k=10, processed_dir="data/processed", *, app_id=None):
    """Return similar games for a title or an exact Steam app ID."""
    data_path = Path(processed_dir)
    games = pd.read_parquet(data_path / "games_aligned.parquet")
    features = load_npz(data_path / "game_content_features.npz")

    if len(games) != features.shape[0]:
        raise ValueError("The output files have different row counts. Rerun the metadata encoder.")
    if top_k < 1:
        raise ValueError("The number of recommendations must be at least 1.")

    if app_id is not None:
        matches = games.index[games["app_id"].eq(app_id)]
        target = f"Steam app ID {app_id}"
    elif title is not None:
        matches = games.index[games["title"].str.strip().str.casefold() == title.strip().casefold()]
        target = f"the title {title!r}"
    else:
        raise ValueError("Choose a game first.")
    if matches.empty:
        raise ValueError(f"No game found with {target}.")

    # Compare the selected game's row with every game in the feature matrix.
    game_row = matches[0]
    scores = cosine_similarity(features[game_row], features).ravel()

    results = games[["app_id", "title"]].copy()
    results["content_score"] = scores
    results = results[results["app_id"] != games.at[game_row, "app_id"]]
    return results.nlargest(top_k, "content_score").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find Steam games with similar metadata.")
    parser.add_argument("title", help="Game title as it appears in the dataset")
    parser.add_argument("--top-k", type=int, default=10, help="Number of games to show")
    args = parser.parse_args()

    try:
        recommendations = recommend_similar_games(args.title, args.top_k)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(recommendations.to_string(index=False))
