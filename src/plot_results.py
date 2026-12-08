
import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = "results"
OUTPUT_DIR = os.path.join(RESULTS_DIR, "accuracy_charts")

CLASSIFIER_NAMES = {
    "logistic_regression": "Logistic Regression",
    "svm": "SVM",
    "mlp": "MLP"
}

EMBEDDING_NAMES = {
    "tfidf": "TF-IDF",
    "count": "CountVectorizer",
    "word2vec": "Word2Vec",
    "glove": "GloVe"
}

DATASET_NAMES = {
    "defactify": "Defactify",
    "defactify_raid": "Defactify + RAID"
}


def load_metrics():
    """Load all experiment metrics, grouped by dataset and classifier."""

    results = {}

    paths = glob.glob(
        os.path.join(RESULTS_DIR, "**", "metrics.json"),
        recursive=True
    )

    paths = [
        path for path in paths
        if OUTPUT_DIR not in path
    ]

    print(f"Found {len(paths)} experiment files.")

    for path in paths:

        with open(path, "r") as f:
            metrics = json.load(f)

        config = metrics.get("experiment_config", {})

        dataset = config.get("training_dataset")
        classifier = config.get("classifier")
        embedding = config.get("embedding_method")

        test_accuracy = metrics.get("test", {}).get("accuracy")
        cross_accuracy = metrics.get(
            "cross_dataset_hc3", {}
        ).get("accuracy")

        if not dataset or not classifier or not embedding:
            print(f"Skipping {path}: missing configuration")
            continue

        if test_accuracy is None or cross_accuracy is None:
            print(f"Skipping {path}: missing accuracy")
            continue

        # Group by training dataset and classifier
        results.setdefault(dataset, {})
        results[dataset].setdefault(classifier, {})

        results[dataset][classifier][embedding] = {
            "test": test_accuracy * 100,
            "cross": cross_accuracy * 100
        }

        print(
            f"Loaded: {dataset} | {classifier} | {embedding}"
        )

    return results


def plot_classifier(dataset, classifier, embedding_results):
    """Plot accuracy comparison for one dataset and classifier."""

    embeddings = [
        name for name in EMBEDDING_NAMES
        if name in embedding_results
    ]

    if not embeddings:
        return

    test_accuracies = [
        embedding_results[name]["test"]
        for name in embeddings
    ]

    cross_accuracies = [
        embedding_results[name]["cross"]
        for name in embeddings
    ]

    x = np.arange(len(embeddings))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2,
        test_accuracies,
        width,
        label="In-dataset Test"
    )

    bars2 = ax.bar(
        x + width / 2,
        cross_accuracies,
        width,
        label="Cross-dataset Test (HC3)"
    )

    ax.bar_label(bars1, fmt="%.2f%%", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.2f%%", padding=3, fontsize=9)

    classifier_name = CLASSIFIER_NAMES.get(
        classifier, classifier
    )

    dataset_name = DATASET_NAMES.get(
        dataset, dataset
    )

    ax.set_title(
        f"{classifier_name} - Training on {dataset_name}",
        fontsize=14
    )

    ax.set_xlabel("Text Representation")
    ax.set_ylabel("Accuracy (%)")

    ax.set_xticks(x)
    ax.set_xticklabels([
        EMBEDDING_NAMES[name] for name in embeddings
    ])

    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{dataset}_{classifier}_accuracy.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_all_datasets(results):
    """Generate separate charts for every dataset and classifier."""

    for dataset, classifiers in results.items():

        for classifier, embedding_results in classifiers.items():

            plot_classifier(
                dataset,
                classifier,
                embedding_results
            )


def main():

    results = load_metrics()

    if not results:
        print("No valid experiment results found.")
        return

    plot_all_datasets(results)


if __name__ == "__main__":
    main()
