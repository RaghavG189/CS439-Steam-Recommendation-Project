import argparse

from src.models.content_based import recommend_similar_games
from src.models.hybrid import PLATFORMS, HybridRecommender


def main():
    parser = argparse.ArgumentParser(description="Get Steam game recommendations.")
    lookup = parser.add_mutually_exclusive_group()
    lookup.add_argument("--game", help="Find games similar to this title")
    lookup.add_argument("--user-id", type=int, help="Get recommendations for a Steam dataset user")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-price", type=float)
    parser.add_argument("--platform", choices=PLATFORMS)
    args = parser.parse_args()

    try:
        if args.game is not None:
            if args.max_price is not None or args.platform is not None:
                parser.error("Budget and platform options are for user or popular recommendations.")
            results = recommend_similar_games(args.game, args.top_k)
        else:
            results = HybridRecommender().recommend(
                args.user_id, args.top_k, args.max_price, args.platform
            )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(results.to_string(index=False) if len(results) else "No games match these filters.")


if __name__ == "__main__":
    main()
