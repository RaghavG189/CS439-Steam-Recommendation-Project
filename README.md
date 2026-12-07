# CS 439 Project — Steam Game Recommendation System

**Team Members:** Raghav Goel (`rg1188`), Ethan Batista (`ehb60`)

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

Dataset Link: https://www.kaggle.com/code/sankalpsthakur/steam-recommendations-time-split-cold-start/input?select=users.csv
Place `games.csv`, `users.csv`, `games_metadata.json`, and `recommendations.csv` in `data/raw/`.

## 1. Build Processed Splits & Models

Run the pipeline modules in this exact order so all models share the same chronological splits and training ID mappings:

```sh
python -m src.data.preprocess
python -m src.features.metadata_encoder
python -m src.models.baseline
python -m src.models.collaborative
```

Preprocessing creates chronological train (80%), validation (10%), and test (10%) splits. The metadata encoder and SVD model align strictly to the same training game IDs. All generated artifacts are saved in `data/processed/`.

## 2. Run the Web App

With the virtual environment active, install Streamlit and start the app:

```sh
python -m pip install "streamlit>=1.50,<2"
python -m streamlit run streamlit_app.py
```

Open the local URL printed in the terminal, usually `http://127.0.0.1:8501`. The app runs locally, and startup skips the email prompt. Try **Similar games** with `Portal 2`, **Personalized picks** with dataset user `0`, or **Popular games** without a user ID. Personalized and popular results support platform and budget filters.

### Terminal demo

```sh
# Find games with similar tags, descriptions, and metadata
python app.py --game "Portal 2" --top-k 5

# Get personalized hybrid recommendations with platform and budget filters
python app.py --user-id 0 --platform win --max-price 20 --top-k 5

# Get cold-start popular recommendations filtered by platform and price
python app.py --platform steam_deck --max-price 20 --top-k 5
```

User `0` exists in the current training ID mappings. You can substitute another `user_id` from `data/processed/train.parquet`. By default, the hybrid ranker averages normalized TF-IDF content scores and SVD collaborative scores, skips games the user already reviewed in training, and falls back to popularity scores for unknown users or requests without a user ID. Valid `--platform` choices are `win`, `mac`, `linux`, and `steam_deck`.

## 3. Evaluation & Report Visualizations

Compare `baseline`, `content`, `svd`, and `hybrid` rankings on a reproducible sample of users with positive test reviews for games in the training catalog (reporting `Precision@K`, `Recall@K`, and `NDCG@K`):

```sh
python -m src.models.evaluate --top-k 10 --max-users 100
```

Generate the chronological split timeline and model comparison charts in `figures/`:

```sh
python -m src.utils.visualizer
```

Open and run the notebooks in `notebooks/` (`01_eda_and_cleaning.ipynb`, `02_content_filtering.ipynb`, `03_collaborative_svd.ipynb`, and `04_hybrid_evaluation.ipynb`) to reproduce the exploratory data analysis charts and inspect intermediate model outputs.

## Project Structure

```text
├── app.py                              # CLI interface for game and user recommendations
├── streamlit_app.py                    # Local web interface
├── data/
│   ├── raw/                            # Raw Kaggle CSV and JSON inputs
│   └── processed/                      # Cleaned splits, ID mappings, and saved model factors
├── figures/                            # High-resolution charts for the final report
├── notebooks/                          # EDA, model inspection, and evaluation notebooks
└── src/
    ├── data/
    │   ├── load_data.py                # Memory-optimized and chunked dataset loaders
    │   └── preprocess.py               # Filtering, affinity scoring, chronological split, and ID maps
    ├── features/
    │   ├── interaction_matrix.py       # Sparse User x Game CSR matrix builder
    │   └── metadata_encoder.py         # TF-IDF text and metadata feature encoder
    ├── models/
    │   ├── baseline.py                 # Damped popularity baseline
    │   ├── collaborative.py            # TruncatedSVD collaborative filtering and rank tuning
    │   ├── content_based.py            # Cosine similarity item-to-item recommender
    │   ├── hybrid.py                   # Hybrid ranker with history exclusion and platform/price filters
    │   └── evaluate.py                 # Precision@K, Recall@K, and NDCG@K benchmark
    └── utils/
        └── visualizer.py               # Matplotlib/Seaborn report figure generator
```