# CS439 Project - Steam Recommendation System

## Setup

Use Python 3.11 and run all commands from the project root directory.

```sh
python3.11 -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell / CMD):
# .venv\Scripts\activate

python -m pip install "numpy==2.2.6" pandas scipy scikit-learn pyarrow matplotlib seaborn jupyter
```

Place `games.csv`, `games_metadata.json`, and `recommendations.csv` in `data/raw/`.

## 1. Build Processed Splits & Models

Run the pipeline modules in this exact order so all models share the same chronological splits and training ID mappings:

```sh
python -m src.data.preprocess
python -m src.features.metadata_encoder
python -m src.models.baseline
python -m src.models.collaborative
```

Preprocessing creates chronological train (80%), validation (10%), and test (10%) splits. The metadata encoder and SVD model align strictly to the same training game IDs. All generated artifacts are saved in `data/processed/`.

## 2. Run the Demo CLI

```sh
# Find games with similar tags, descriptions, and metadata
python app.py --game "Portal 2" --top-k 5

# Get personalized hybrid recommendations with platform and budget filters
python app.py --user-id USER_ID --platform win --max-price 20 --top-k 5

# Get cold-start popular recommendations filtered by platform and price
python app.py --platform steam_deck --max-price 20 --top-k 5
```

Replace `USER_ID` with a `user_id` from the training dataset (`data/processed/train.parquet`). By default, the hybrid ranker averages normalized TF-IDF content scores and SVD collaborative scores, skips games the user already reviewed in training, and falls back to popularity scores for unknown users or requests without a user ID. Valid `--platform` choices are `win`, `mac`, `linux`, and `steam_deck`.

## 3. Evaluation & Report Visualizations

Compare `baseline`, `content`, `svd`, and `hybrid` rankings on a reproducible sample of users with positive test reviews for games in the training catalog (reporting `Precision@K`, `Recall@K`, and `NDCG@K`):

```sh
python -m src.models.evaluate --top-k 10 --max-users 100
```

The script compares popularity, content, SVD, and hybrid rankings on a reproducible sample of users with positive test reviews for games in the training catalog. It reports Precision@K, Recall@K, and NDCG@K. The notebooks show the content lookup, saved SVD factors, and evaluation.
