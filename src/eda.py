from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"


def markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(value) for value in row.tolist()) + " |")
    return "\n".join(lines)


def main() -> None:
    sns.set_theme(style="whitegrid")
    FIGURES.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(RAW / "train.csv")

    class_distribution = (
        train["anomaly"].value_counts().rename_axis("anomaly").reset_index(name="count")
    )
    channel_rates = (
        train.groupby("channel")["anomaly"]
        .mean()
        .sort_values(ascending=False)
        .round(4)
        .rename("anomaly_rate")
        .reset_index()
    )
    top_corr = (
        train.select_dtypes(include="number")
        .corr(numeric_only=True)["anomaly"]
        .drop("anomaly")
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .head(10)
        .round(4)
        .rename("correlation")
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    summary_lines = [
        "# Dataset Summary",
        "",
        f"- Train shape: {train.shape}",
        f"- Test shape: {pd.read_csv(RAW / 'test.csv').shape}",
        f"- Channels: {train['channel'].nunique()}",
        f"- Positive rate: {train['anomaly'].mean():.4f}",
        "",
        "## Class distribution",
        "",
        markdown_table(class_distribution),
        "",
        "## Anomaly rate by channel",
        "",
        markdown_table(channel_rates),
        "",
        "## Top absolute correlations with anomaly",
        "",
        markdown_table(top_corr),
    ]

    (DOCS / "DATASET_SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")

    plt.figure(figsize=(5, 4))
    ax = sns.countplot(data=train, x="anomaly")
    ax.set_title("Class Distribution in Training Set")
    ax.set_xlabel("anomaly")
    ax.set_ylabel("count")
    plt.tight_layout()
    plt.savefig(FIGURES / "class_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 4))
    ax = sns.barplot(data=channel_rates, x="channel", y="anomaly_rate")
    ax.set_title("Anomaly Rate by Channel")
    ax.set_xlabel("channel")
    ax.set_ylabel("anomaly rate")
    ax.set_ylim(0, 0.8)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(FIGURES / "anomaly_rate_by_channel.png", dpi=200)
    plt.close()

    corr = top_corr.set_index("feature")["correlation"]
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=corr.values, y=corr.index, orient="h")
    ax.set_title("Top Correlations with anomaly")
    ax.set_xlabel("correlation")
    ax.set_ylabel("feature")
    plt.tight_layout()
    plt.savefig(FIGURES / "top_correlations.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
