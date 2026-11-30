# CS439 Project - Steam Recommendation System

Find similar Steam games by title or get personalized recommendations from a user's review history.

## What we built

- Cleaned the Steam game and review data and split reviews by date into training, validation, and test sets.
- Encoded game titles, ratings, tags, and descriptions with TF-IDF and added price, review, and platform features for the content model.
- Built a popularity baseline from training reviews and trained an SVD model to learn patterns in user reviews.
- Combined content and SVD scores in a hybrid ranker that skips previously reviewed games and supports budget and platform filters.
- Added a terminal demo and notebooks for exploring the models. The exported charts are in `figures/`.

## Setup

Use Python 3.11 and run the commands from the project root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==2.2.6" pandas scipy scikit-learn pyarrow
```

Put `games.csv`, `games_metadata.json`, and `recommendations.csv` in `data/raw/`. Build the model files in this order:

```sh
python -m src.data.preprocess
python -m src.features.metadata_encoder
python -m src.models.baseline
python -m src.models.collaborative
```

Preprocessing creates chronological train, validation, and test splits. The encoder and SVD use the same training game IDs. Generated files are saved in `data/processed/`.

## Demo

```sh
python app.py --game "Portal 2" --top-k 5
python app.py --user-id USER_ID --platform win --max-price 20 --top-k 5
python app.py --platform steam_deck --max-price 20 --top-k 5
```

Replace `USER_ID` with a user ID from the dataset. The hybrid averages content and SVD scores by default and skips games the user reviewed in training. Unknown users and requests without a user ID get popular games.

## Evaluation

```sh
python -m src.models.evaluate --top-k 10 --max-users 100
```

The script compares popularity, content, SVD, and hybrid rankings on a reproducible sample of users with positive test reviews for games in the training catalog. It reports Precision@K, Recall@K, and NDCG@K. The notebooks show the content lookup, saved SVD factors, and evaluation.

In our 100-user test run, SVD had the highest Recall@10 at 5.87%. The hybrid model reached 5.09%.
