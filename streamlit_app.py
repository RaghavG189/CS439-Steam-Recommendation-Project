from pathlib import Path

import pandas as pd
import streamlit as st

from src.models.content_based import recommend_similar_games
from src.models.hybrid import HybridRecommender


PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"
PLATFORM_NAMES = {"win": "Windows", "mac": "macOS", "linux": "Linux", "steam_deck": "Steam Deck"}


@st.cache_resource
def load_recommender():
    return HybridRecommender(PROCESSED_DIR)


@st.cache_data
def load_game_details():
    return pd.read_parquet(
        PROCESSED_DIR / "games_aligned.parquet",
        columns=["app_id", "title", "price_final", *PLATFORM_NAMES],
    )


def game_art(app_id):
    return f"https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/{app_id}/header.jpg"


@st.cache_data
def game_picker_options():
    games = load_game_details()[["app_id", "title"]].dropna(subset=["title"])
    games = games.sort_values("title", key=lambda titles: titles.str.casefold())
    titles = games["title"].str.strip()
    repeated = titles.str.casefold().duplicated(keep=False)
    labels = titles.where(~repeated, titles + " (Steam ID " + games["app_id"].astype(str) + ")")
    return dict(zip(games["app_id"], labels))


def show_results(results):
    if results.empty:
        st.info("No games match your filters. Try raising the budget or choosing another platform.")
        return

    details = load_game_details().drop(columns="title")
    results = results.drop(columns=["price_final"], errors="ignore")
    results = results.merge(details, on="app_id", how="left")
    results["platforms"] = results[list(PLATFORM_NAMES)].apply(
        lambda row: ", ".join(PLATFORM_NAMES[key] for key in PLATFORM_NAMES if row[key] == True),
        axis=1,
    )
    results.insert(0, "rank", range(1, len(results) + 1))
    results["artwork"] = results["app_id"].map(game_art)
    st.subheader("Recommendations")
    st.dataframe(
        results[["rank", "artwork", "title", "price_final", "platforms"]],
        hide_index=True,
        width="stretch",
        column_config={
            "rank": st.column_config.NumberColumn("Rank", width="small"),
            "artwork": st.column_config.ImageColumn("Artwork", width="medium"),
            "title": st.column_config.TextColumn("Game", width="large"),
            "price_final": st.column_config.NumberColumn("Price (USD)", format="dollar"),
            "platforms": st.column_config.TextColumn("Platforms"),
        },
    )


def main():
    st.set_page_config(page_title="Steam Game Recommender", page_icon="🎮", layout="centered")
    st.title("Steam Game Recommender")

    mode = st.radio(
        "Recommendation type",
        ["Similar games", "Personalized picks", "Popular games"],
        horizontal=True,
    )
    if mode == "Similar games":
        try:
            options = game_picker_options()
        except FileNotFoundError:
            st.error("Game data is missing. Run the build commands in the README first.")
            return
        app_id = st.selectbox(
            "Game title",
            options=list(options),
            index=None,
            format_func=options.__getitem__,
            placeholder="Start typing a title, such as Portal 2",
        )
        if app_id is not None:
            st.image(game_art(app_id), caption=options[app_id], width=240)

    with st.form(f"recommendations_{mode}"):
        if mode == "Personalized picks":
            user_id = st.number_input("Dataset user ID", min_value=0, value=0, step=1)

        if mode != "Similar games":
            platform_col, budget_col = st.columns(2)
            platform = platform_col.selectbox(
                "Platform",
                [None, *PLATFORM_NAMES],
                format_func=lambda key: PLATFORM_NAMES.get(key, "Any platform"),
            )
            budget = budget_col.number_input(
                "Maximum price (USD)", min_value=0.0, value=None, step=1.0,
                placeholder="Any price",
            )

        top_k = st.select_slider("Number of games", options=[5, 10, 15, 20], value=5)
        submitted = st.form_submit_button(
            "Find games", type="primary", disabled=mode == "Similar games" and app_id is None
        )

    if not submitted:
        return

    try:
        with st.spinner("Finding games…"):
            if mode == "Similar games":
                results = recommend_similar_games(top_k=top_k, processed_dir=PROCESSED_DIR, app_id=app_id)
            else:
                model = load_recommender()
                selected_user = user_id if mode == "Personalized picks" else None
                results = model.recommend(selected_user, top_k, budget, platform)
                if selected_user is not None and selected_user not in model.user_to_idx:
                    st.info("This user has no training history. Showing popular games instead.")
            show_results(results)
    except FileNotFoundError:
        st.error("Model files are missing. Run the build commands in the README first.")
    except ValueError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
