
"""Process X-Ray — Model Performance Visualizations."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


METRICS_PATH = Path("reports/ml_baseline_metrics.json")
OUTPUT_DIR = Path("reports/figures")


def load_metrics():
    """Load previously saved experiment metrics."""

    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {METRICS_PATH}. "
            "Run training on the real dataset first."
        )

    with METRICS_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def plot_validation_comparison(results):
    """Compare validation PR-AUC across models."""

    validation = results["validation_results"]

    names = list(validation.keys())
    scores = [validation[name]["pr_auc"] for name in names]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(names, scores)

    ax.set_title("Process X-Ray — Validation PR-AUC")
    ax.set_ylabel("Average Precision")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.02,
            f"{score:.3f}",
            ha="center",
        )

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "validation_comparison.png",
        dpi=200,
    )
    plt.close(fig)


def plot_test_metrics(results):
    """Visualize final test classification metrics."""

    metrics = results["test_results"]

    metric_names = [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "precision_at_top_10_percent",
    ]

    values = [metrics[name] for name in metric_names]

    labels = [
        "PR-AUC",
        "ROC-AUC",
        "Precision",
        "Recall",
        "F1",
        "Precision@10%",
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(labels, values)

    ax.set_title(
        f"Final Test — {results['selected_model']}"
    )
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
        )

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "test_metrics.png",
        dpi=200,
    )
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = load_metrics()

    plot_validation_comparison(results)
    plot_test_metrics(results)

    print("Performance visualizations generated.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
