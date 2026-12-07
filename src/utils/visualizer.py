from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_chronological_splits(processed_dir="data/processed", figures_dir="figures"):
    """Plot monthly review volume across Train (80%), Val (10%), and Test (10%) splits."""
    proc_path = Path(processed_dir)
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    splits = []
    for name in ("train", "val", "test"):
        df = pd.read_parquet(proc_path / f"{name}.parquet", columns=["date"])
        df["split"] = name.capitalize()
        splits.append(df)

    all_recs = pd.concat(splits, ignore_index=True)
    all_recs["year_month"] = all_recs["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        all_recs.groupby(["year_month", "split"], as_index=False)
        .size()
        .rename(columns={"size": "review_count"})
    )

    plt.figure(figsize=(11, 4.5))
    palette = {"Train": "#2b5c8f", "Val": "#e68a00", "Test": "#2e8b57"}
    sns.lineplot(
        data=monthly,
        x="year_month",
        y="review_count",
        hue="split",
        hue_order=["Train", "Val", "Test"],
        palette=palette,
        linewidth=2,
    )
    plt.title("Chronological Split of Filtered Steam Reviews (80% Train / 10% Val / 10% Test)")
    plt.xlabel("Review Date")
    plt.ylabel("Monthly Review Count")
    plt.legend(title="Dataset Split")
    plt.tight_layout()

    out_file = fig_path / "04_chronological_splits.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    return out_file


def plot_model_comparison(report_df, figures_dir="figures"):
    """Plot grouped bar chart of Precision@K, Recall@K, and NDCG@K across all four models."""
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    metric_cols = [c for c in report_df.columns if "@" in c]
    plot_df = report_df[metric_cols].reset_index().melt(
        id_vars="Model", var_name="Metric", value_name="Score"
    )
    plot_df["Model"] = plot_df["Model"].str.upper()

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette="viridis")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", fontsize=8, padding=2)

    plt.title("Recommendation Ranking Performance Comparison")
    plt.xlabel("Evaluation Metric")
    plt.ylabel("Mean Score")
    plt.legend(title="Model")
    plt.tight_layout()

    out_file = fig_path / "05_model_comparison.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    return out_file


if __name__ == "__main__":
    from src.models.evaluate import evaluate_models

    split_fig = plot_chronological_splits()
    print(f"Saved {split_fig}")

    report = evaluate_models(top_k=10, max_users=100)
    comp_fig = plot_model_comparison(report)
    print(f"Saved {comp_fig}")